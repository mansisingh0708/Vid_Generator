"""The director: the AI that decides which tool to call next, until the user is needed.

    notes = run_round(tools, job_id, llm)

It is built with LangGraph. One "round" (everything the agent does between two
answers from the user) is this small graph:

    START ──► choose ──► act ──┬──► choose          (more work to do)
                │              ├──► wait_for_user ──► END   (a tool asked for the user)
                │              └──► END             (stuck: 3 mistakes in a row)
                └──► END                            (job finished, too many steps, or a bad answer)

* choose        The AI reads a short summary of the job and picks ONE tool (a NextStep).
                The summary names the usual next step. If the AI's last choice was
                refused, the AI is not asked: the usual next step is taken instead.
* act           The code runs that tool. If the tool refuses ("not now, do X first"),
                the refusal is noted and the AI reads it on its next turn.
* wait_for_user The human-in-the-loop pause. The round ends; the job waits in the
                SQLite job store until the user answers, then a new round starts.

The agent only chooses the order. agent/tools.py decides whether a call is
allowed, so a wrong choice gives an error, never a skipped review or an
unplanned purchase. A small AI model (gpt-5-nano) sometimes repeats the same
wrong choice, so after a refusal the usual order decides (see usual_next_step). Between rounds, the job record in the job store
is the graph's memory, so LangGraph's own checkpointer is not needed.
"""

import time
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from agent.tools import WAIT_FOR_USER, ToolError, VideoTools
from core.llm import LLM, LLMBadOutput, load_prompt
from core.pipeline import load_job
from shared import metrics
from shared.schemas import FINAL_STATUSES, Job, JobStatus, SceneStatus
from shared.telemetry import tracer

MAX_STEPS = 25       # a whole round is ~10 steps; this only stops a loop
MAX_MISTAKES = 3     # tool calls in a row that don't work: the agent is stuck, so stop
CHOICE_TRIES = 3     # ask the AI again when its answer cannot be read, at most this often
MAX_SCENE_TRIES = 3  # a scene that failed after this many starts in one round: stop and tell the person

class NextStep(BaseModel):
    """What the AI fills in each turn."""

    tool: Literal[
        "plan_storyboard", "write_script", "generate_image", "generate_video",
        "synthesize_voice", "render_final_video", "request_user_review",
    ]
    scene: int | None = None                                  # for generate_image / generate_video
    review: Literal["plan", "media", "final_video"] | None = None  # for request_user_review
    why: str


class RoundState(TypedDict):
    """What the graph remembers during one round. Each node returns the parts it changes."""

    job_id: str
    notes: list[str]        # what happened, one line per step
    step: NextStep | None   # the AI's latest choice (None: nothing more to do)
    steps: int              # how many choices the AI has made this round
    mistakes: int           # tool calls in a row that did not work
    waiting: bool           # True when a tool asked for the user
    tried: list[str]        # every tool called this round, e.g. "generate_image(2)"


def build_round_graph(tools: VideoTools, llm: LLM, say=lambda note: None):
    """Make the graph for one round. ``llm`` is the AI that chooses (or the free SimpleDirector)."""
    system = load_prompt("director")

    def choose(state: RoundState) -> dict:
        """Node: ask the AI for the next tool."""
        job = load_job(tools.jobs_dir, state["job_id"])
        if job.status in FINAL_STATUSES:
            return {"step": None}
        if state["steps"] >= MAX_STEPS:
            return {"step": None, "notes": state["notes"] + [f"Stopping: {MAX_STEPS} steps without reaching a review."]}
        failing = keeps_failing(job, state["notes"])
        if failing:  # trying the same thing again would only fail again (e.g. the picture service refuses it)
            return {"step": None, "notes": state["notes"] + [failing]}
        usual = usual_next_step(job, state["tried"])
        if state["mistakes"] > 0:
            # The AI's last choice was refused. Asking it again often gives the same wrong
            # answer, so this time the usual order decides.
            return {"step": usual, "steps": state["steps"] + 1}

        message = job_summary(job) + f"\nUsual next step: {_name(usual)} ({usual.why})" + _last_steps(state["notes"])
        for attempt in range(1, CHOICE_TRIES + 1):  # an odd answer now and then is no reason to stop
            try:
                step = llm.generate(system, message, NextStep)
                return {"step": step, "steps": state["steps"] + 1}
            except LLMBadOutput as error:
                if attempt == CHOICE_TRIES:
                    return {"step": None, "notes": state["notes"] + [f"The director's answer was unusable: {error}"]}

    def act(state: RoundState) -> dict:
        """Node: run the chosen tool, and note what happened."""
        step = state["step"]
        try:
            result = _call(tools, state["job_id"], step)
        except ToolError as error:
            # Not a failure: the tool explains the right next move, and the AI reads it next turn.
            note = f"{_name(step)} -> {error}"
            say(note)
            notes = state["notes"] + [note]
            mistakes = state["mistakes"] + 1
            if mistakes >= MAX_MISTAKES:
                notes.append(f"Stopping: {MAX_MISTAKES} tool calls in a row did not work.")
            return {"notes": notes, "mistakes": mistakes, "tried": state["tried"] + [_name(step)]}
        note = f"{_name(step)} -> {result}"
        say(note)
        return {"notes": state["notes"] + [note], "mistakes": 0, "waiting": WAIT_FOR_USER in result,
                "tried": state["tried"] + [_name(step)]}

    def wait_for_user(state: RoundState) -> dict:
        """Node: the human-in-the-loop pause. Note it in the job's event log; the round ends."""
        tools.log_event(state["job_id"], "agent_paused", reason="waiting for the user")
        return {}

    def after_choose(state: RoundState) -> str:
        """Edge: run the chosen tool, or stop if there is nothing to run."""
        if state["step"] is None:
            return END
        return "act"

    def after_act(state: RoundState) -> str:
        """Edge: pause for the user, stop if stuck, or choose the next tool."""
        if state["waiting"]:
            return "wait_for_user"
        if state["mistakes"] >= MAX_MISTAKES:
            return END
        return "choose"

    graph = StateGraph(RoundState)
    graph.add_node("choose", choose)
    graph.add_node("act", act)
    graph.add_node("wait_for_user", wait_for_user)
    graph.add_edge(START, "choose")
    graph.add_conditional_edges("choose", after_choose, ["act", END])
    graph.add_conditional_edges("act", after_act, ["choose", "wait_for_user", END])
    graph.add_edge("wait_for_user", END)
    return graph.compile()


def run_round(tools: VideoTools, job_id: str, llm: LLM, say=lambda note: None) -> list[str]:
    """Work until the user is needed. Returns what happened, one line per step."""
    graph = build_round_graph(tools, llm, say)
    start: RoundState = {"job_id": job_id, "notes": [], "step": None, "steps": 0, "mistakes": 0, "waiting": False,
                         "tried": []}
    # Each turn is two graph steps (choose + act), so allow a little more than twice MAX_STEPS.
    end = graph.invoke(start, {"recursion_limit": 2 * MAX_STEPS + 5})
    return end["notes"]


class SimpleDirector:
    """A stand-in for the AI that just follows the usual order. Free, and used for
    placeholder runs. It has the same ``generate`` method, so ``run_round`` can't tell them apart."""

    def __init__(self, jobs_dir, job_id: str):
        self.jobs_dir = jobs_dir
        self.job_id = job_id
        self.started: set[str] = set()  # background work does not show on the job at once

    def generate(self, system: str, user: str, schema: type[NextStep]) -> NextStep:
        job = load_job(self.jobs_dir, self.job_id)
        step = usual_next_step(job, self.started)
        self.started.add(_name(step))
        return step


def usual_next_step(job: Job, started) -> NextStep:
    """The next tool in the usual order (the order prompts/director.md describes).
    ``started``: the tools already called this round, like "generate_image(2)". Scenes and
    the voice are made in the background, so the job does not show them as started at once."""
    if job.plan is None:
        return NextStep(tool="plan_storyboard", why="no plan yet")
    if job.status == JobStatus.AWAITING_PLAN_REVIEW and job.feedback:
        return NextStep(tool="plan_storyboard", why="the user asked for plan changes")
    if job.status == JobStatus.PLANNING:
        return NextStep(tool="request_user_review", review="plan", why="the plan is ready")
    if job.status == JobStatus.SCRIPTING:
        return NextStep(tool="write_script", why="the user approved the plan")
    if job.status == JobStatus.GENERATING:
        if job.voice_file is None and "synthesize_voice" not in started:
            return NextStep(tool="synthesize_voice", why="the voice is not made")
        for segment in job.plan.segments:
            step = NextStep(tool=f"generate_{segment.type.value}", scene=segment.index, why="not made yet")
            status = job.scene(segment.index).status
            if status == SceneStatus.FAILED:
                return step  # try a failed scene again
            if status in (SceneStatus.PENDING, SceneStatus.REJECTED) and _name(step) not in started:
                return step
        return NextStep(tool="request_user_review", review="media", why="every scene is started")
    if job.status == JobStatus.AWAITING_MEDIA_REVIEW:
        return NextStep(tool="render_final_video", why="the user approved every scene")
    if job.status == JobStatus.RENDERING and job.voice_file is None and "synthesize_voice" not in started:
        return NextStep(tool="synthesize_voice", why="the user changed the narration")
    if job.needs_render or not job.final_videos:
        return NextStep(tool="render_final_video", why="the video needs (re-)rendering")
    return NextStep(tool="request_user_review", review="final_video", why="the video is rendered")


def keeps_failing(job: Job, notes: list[str]) -> str | None:
    """The reason to stop, if a scene failed again after being started MAX_SCENE_TRIES times this round."""
    for scene in job.scenes:
        if scene.status != SceneStatus.FAILED:
            continue
        number = scene.scene_index
        starts = sum(note.startswith((f"generate_image({number}) -> Started", f"generate_video({number}) -> Started"))
                     for note in notes)
        if starts >= MAX_SCENE_TRIES:
            return (f"Scene {number} failed {starts} times in a row, so the director stopped. "
                    f"The error: {job.last_error or 'unknown'}")
    return None


def job_summary(job: Job) -> str:
    """The short description of where the job stands, written fresh each turn."""
    lines = [
        f'Job {job.id}: "{job.prompt}"',
        f"Status: {job.status}",
        f"Credits: {job.credits_spent:g} spent, {job.credits_left:g} left",
    ]
    if job.feedback:
        lines.append(f'The user asked for these plan changes: "{job.feedback}"')
    if job.plan:
        lines.append("Scenes:")
        for segment in job.plan.segments:
            scene = job.scene(segment.index)
            note = f"  {segment.index}. {segment.type.value} {segment.duration:g}s — {scene.status.value}"
            if scene.status == SceneStatus.REJECTED and scene.feedback:
                note += f' — the user asked for: "{scene.feedback}"'
            lines.append(note)
    lines.append(f"Script: {'written' if job.script else 'not written'}")
    lines.append(f"Voice: {'ready' if job.voice_file else 'not made'}")
    lines.append(f"Final videos so far: {len(job.final_videos)}")
    if job.needs_render:
        lines.append("The video must be rendered again (call render_final_video).")
    if job.last_error:
        lines.append(f"Last error: {job.last_error}")
    return "\n".join(lines)


def _last_steps(notes: list[str], keep: int = 6) -> str:
    if not notes:
        return "\n\nYou have not called any tool yet for this round."
    return "\n\nWhat you did this round (oldest first):\n" + "\n".join(f"- {note}" for note in notes[-keep:])


def _call(tools: VideoTools, job_id: str, step: NextStep) -> str:
    """Run the tool the AI chose, timing it for the dashboard and the trace."""
    started, outcome = time.perf_counter(), "ok"
    try:
        with tracer.start_as_current_span(f"tool {_name(step)}"):
            return _run_tool(tools, job_id, step)
    except ToolError:
        outcome = "refused"  # the tool said "not now"; the AI reads why and tries something else
        raise
    except Exception:
        outcome = "error"
        raise
    finally:
        metrics.TOOL_SECONDS.labels(step.tool, outcome).observe(time.perf_counter() - started)


def _run_tool(tools: VideoTools, job_id: str, step: NextStep) -> str:
    if step.tool == "plan_storyboard":
        return tools.plan_storyboard(job_id)
    if step.tool == "write_script":
        return tools.write_script(job_id)
    if step.tool == "synthesize_voice":
        return tools.synthesize_voice(job_id)
    if step.tool == "render_final_video":
        return tools.render_final_video(job_id)
    if step.tool == "generate_image":
        return tools.generate_image(job_id, _scene(step))
    if step.tool == "generate_video":
        return tools.generate_video(job_id, _scene(step))
    # The only tool left is request_user_review.
    if step.review is None:
        raise ToolError("request_user_review needs review='plan', 'media' or 'final_video'.")
    return tools.request_user_review(job_id, step.review)


def _scene(step: NextStep) -> int:
    if step.scene is None:
        raise ToolError(f"{step.tool} needs a scene number.")
    return step.scene


def _name(step: NextStep) -> str:
    extra = step.scene if step.scene is not None else step.review
    return f"{step.tool}({extra})" if extra is not None else step.tool
