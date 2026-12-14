"""The director: runs the 7 tools in a fixed order until the user is needed.

    notes = run_round(tools, job_id)

No AI picks the next tool: ``usual_next_step`` looks at the saved job and returns it. (An AI
used to pick, but the order is fixed, so it only added cost, waiting and wrong choices.) The AI
still does the creative work inside the tools: the plan, script, voice and pictures.

It is built with LangGraph. One "round" (everything the director does between two
answers from the user) is this small graph:

    START ──► choose ──► act ──┬──► choose          (more work to do)
                │              ├──► wait_for_user ──► END   (a tool asked for the user)
                │              └──► END             (stuck: 3 mistakes in a row)
                └──► END                            (job finished, too many steps, or a scene keeps failing)

* choose        Reads the saved job and finds the next step in the fixed order.
* act           Runs that tool. If the tool refuses or fails, the reason is noted and
                the order is asked again.
* wait_for_user The human-in-the-loop pause. The round ends; the job waits in the
                job store until the user answers, then a new round starts.

agent/tools.py still checks every call ("is this allowed now?"), so a mistake in the
order gives an error, never a skipped review or an unplanned purchase. Between rounds, the
job record in the job store is the graph's memory, so LangGraph's own checkpointer is not needed.
"""

import time
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from agent.tools import WAIT_FOR_USER, ToolError, VideoTools
from core.pipeline import load_job
from shared import metrics
from shared.schemas import FINAL_STATUSES, Job, JobStatus, SceneStatus
from shared.telemetry import tracer

MAX_STEPS = 60       # a round is the number of scenes (at most 30, in a 60 s video) + 6; this only stops a loop
MAX_MISTAKES = 3     # tool calls in a row that don't work: the director is stuck, so stop
MAX_SCENE_TRIES = 3  # a scene that failed after this many starts in one round: stop and tell the person


class NextStep(BaseModel):
    """One step of the fixed order: which tool to run, and why."""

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
    step: NextStep | None   # the step to run now (None: nothing more to do)
    steps: int              # how many steps were chosen this round
    mistakes: int           # tool calls in a row that did not work
    waiting: bool           # True when a tool asked for the user
    tried: list[str]        # every tool called this round, e.g. "generate_image(2)"


def build_round_graph(tools: VideoTools, say=lambda note: None):
    """Make the graph for one round. ``say`` is called with each note (e.g. ``print``)."""

    def choose(state: RoundState) -> dict:
        """Node: find the next tool in the fixed order."""
        job = load_job(tools.jobs_dir, state["job_id"])
        if job.status in FINAL_STATUSES:
            return {"step": None}
        if state["steps"] >= MAX_STEPS:
            return {"step": None, "notes": state["notes"] + [f"Stopping: {MAX_STEPS} steps without reaching a review."]}
        failing = keeps_failing(job, state["notes"])
        if failing:  # trying the same thing again would only fail again (e.g. the picture service refuses it)
            return {"step": None, "notes": state["notes"] + [failing]}
        return {"step": usual_next_step(job, state["tried"]), "steps": state["steps"] + 1}

    def act(state: RoundState) -> dict:
        """Node: run the chosen tool, and note what happened."""
        step = state["step"]
        try:
            result = _call(tools, state["job_id"], step)
        except Exception as error:
            # A ToolError means the tool said "not now" and why. Any other error (a service failed,
            # a file was missing) is noted the same way, so one broken step never ends the round:
            # the fixed order tries again, and only MAX_MISTAKES in a row stop it, with the error
            # kept for the user.
            if not isinstance(error, ToolError):
                tools.note_error(state["job_id"], f"{_name(step)} failed: {error}")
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


def run_round(tools: VideoTools, job_id: str, say=lambda note: None) -> list[str]:
    """Work until the user is needed. Returns what happened, one line per step."""
    graph = build_round_graph(tools, say)
    start: RoundState = {"job_id": job_id, "notes": [], "step": None, "steps": 0, "mistakes": 0, "waiting": False,
                         "tried": []}
    # Each turn is two graph steps (choose + act), so allow a little more than twice MAX_STEPS.
    end = graph.invoke(start, {"recursion_limit": 2 * MAX_STEPS + 5})
    return end["notes"]


def usual_next_step(job: Job, started) -> NextStep:
    """The next tool in the fixed order, from what the saved job already has. No AI is asked.
    ``started``: the tools already called this round, like "generate_image(2)". Scenes and
    the voice are made in the background, so the job does not show them as started at once."""
    if job.plan is None:
        return NextStep(tool="plan_storyboard", why="no plan yet")
    if job.status in (JobStatus.AWAITING_PLAN_REVIEW, JobStatus.PLANNING) and job.feedback:
        return NextStep(tool="plan_storyboard", why="the user asked for plan changes")
    if job.status == JobStatus.PLANNING:  # only jobs that stop for a plan review (not "auto")
        return NextStep(tool="request_user_review", review="plan", why="the plan is ready")
    if job.status == JobStatus.SCRIPTING:
        return NextStep(tool="write_script", why="the plan is ready")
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


def _call(tools: VideoTools, job_id: str, step: NextStep) -> str:
    """Run the chosen tool, timing it for the dashboard and the trace."""
    started, outcome = time.perf_counter(), "ok"
    try:
        with tracer.start_as_current_span(f"tool {_name(step)}"):
            return _run_tool(tools, job_id, step)
    except ToolError:
        outcome = "refused"  # the tool said "not now", and why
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
