/* The CineMorph page's behaviour. Plain JavaScript, no framework.

   How it works, in short:
   * api() talks to the server. Every address starts with /api. The browser sends
     the login cookie by itself, so this file never sees or stores a password.
   * start() runs when the page opens: it asks the server who you are. If you are
     not logged in (and the server needs it), it shows the log-in screen.
   * The studio draws one video at a time into <main>, picking a "panel" for the
     video's status (working, the finished video, ...). While the director
     is working, it asks the server again every 2 seconds and redraws.
     New videos go straight from the prompt to the finished video; every change
     is made from there (finalPanel). The plan and scene reviews (planPanel,
     mediaPanel) are only for videos made with "auto": false.
   * Buttons call small functions (sendFinalChanges, adjustByWords, ...) that POST
     the answer, then redraw with what the server sends back.

   Anything typed by a person or made by the AI goes through esc() before it is
   put into the page, so it can never act as HTML or a script.
*/
"use strict";

const POLL_SECONDS = 2;
const LIST_REFRESH_SECONDS = 8;
const CREDITS_PER_CLIP = 16;   // CREDITS_PER_VIDEO in shared/config.py
const CREDITS_PER_JOB = 4;     // every video, in real mode (shared/config.py)
const MAX_MEDIA_ROUNDS = 3;
const MAX_CLIPS = 4;           // MAX_VIDEO_SCENES in shared/config.py
const CLIP_SECONDS = 5;        // VIDEO_SCENE_SECONDS in shared/config.py
const FONTS = ["Poppins", "Anton", "Bebas Neue", "Archivo Black", "Classic"];  // FONTS in shared/schemas.py
const TRANSITIONS = ["crossfade", "flash", "none"];                   // TRANSITIONS in shared/schemas.py
const MOTIONS = ["mixed", "zoom_in", "zoom_out", "pan", "none"];      // MOTIONS in shared/schemas.py
const MUSIC_STYLES = ["auto", "pop", "house", "hip_hop", "tropical", "uplifting", "calm"];  // MUSIC_STYLES in shared/schemas.py
const CHOICE_NAMES = {             // how those choices are shown
  crossfade: "Crossfade", flash: "White flash", none: "None", mixed: "Mixed zoom and pan",
  zoom_in: "Zoom in", zoom_out: "Zoom out", pan: "Pan",
  auto: "Picked for this video", pop: "Pop (bouncy)", house: "House (dance)", hip_hop: "Hip-hop (laid-back)",
  tropical: "Tropical (marimba)", uplifting: "Uplifting (piano)", calm: "Calm (no drums)",
};
const GAPS_LOUDER = 2.3;          // music between voice lines vs under the voice (music_volume_gaps / music_volume)
const LINE_SPEED = [0.8, 1.3];     // the narration pace slider: MIN_ and MAX_LINE_SPEED in shared/config.py
const MUSIC_NOTE = "your assets/bgMusic.mp3, or an original tune made for the video";
const WORDS_PER_SECOND = [1.5, 2.2];  // how fast narration may be: MIN_ and MAX_WORDS_PER_SECOND in shared/config.py
const ADVERT_WORDS_PER_SECOND = [1.9, 2.5];  // an advert talks faster: ADVERT_MIN_ and ADVERT_MAX_WORDS_PER_SECOND
const FINISHED = ["done", "cancelled", "expired", "failed"];
const WORKING = ["planning", "scripting", "generating", "rendering"];

// status -> [words shown to people, colour group in style.css]
const STATUS = {
  started: ["Starting", "work"], planning: ["Planning", "work"], scripting: ["Writing", "work"],
  generating: ["Making scenes", "work"], rendering: ["Editing", "work"],
  awaiting_plan_review: ["Review the plan", "review"], awaiting_media_review: ["Review the scenes", "review"],
  awaiting_final_review: ["Ready", "review"],
  needs_input: ["Needs you", "attention"], interrupted: ["Paused", "attention"],
  done: ["Done", "done"], cancelled: ["Cancelled", "ended"], expired: ["Expired", "ended"], failed: ["Failed", "failed"],
};
const WORKING_TEXT = {
  started: "Starting your video…",
  planning: "Checking your idea and planning the scenes…",
  scripting: "Writing the narration…",
  generating: "Making the pictures, clips and voice…",
  rendering: "Editing the final video…",
};
const IDEAS = [
  "A fox exploring an autumn forest at dawn",
  "A lighthouse keeper's last night before the storm",
  "A tiny robot learning to paint in a sunny studio",
  "The history of coffee in 15 seconds",
  "A paper boat's journey down a rainy street",
];

let me = null;          // who is logged in: {name, email, login, credits}
let jobs = [];          // the history in the sidebar (newest first)
let costs = {};         // {real, text_usd, images_usd}
let current = null;     // the video on screen
let pollTimer = null;
let listTimer = null;
let authMode = "login"; // "login" or "signup"

// ── Talking to the server ──────────────────────────────────────────────────

async function api(method, path, body) {
  const options = { method, headers: {}, credentials: "same-origin" };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch("/api" + path, options);
  } catch {
    throw new Error("Cannot reach the server. Is it running?");
  }
  let data = null;
  try { data = await response.json(); } catch { /* not JSON, e.g. an empty answer */ }

  if (response.status === 401 && !path.startsWith("/auth/")) {
    showAuth();  // the session ended (or never started): log in again
    throw new Error("Please log in.");
  }
  if (!response.ok) {
    let detail = data && data.detail;
    if (Array.isArray(detail)) detail = detail[0] && detail[0].msg;  // FastAPI's "this field is wrong"
    const error = new Error(typeof detail === "string" ? detail : `Something went wrong (error ${response.status}).`);
    error.status = response.status;  // e.g. 402: not enough credits
    throw error;
  }
  return data;
}

/* Disable a button while its request runs, and show any error. */
async function busy(button, work, showError = toast) {
  if (button) { button.disabled = true; button.classList.add("loading"); }
  try {
    await work();
  } catch (error) {
    showError(error.message, "error");
  } finally {
    if (button && button.isConnected) { button.disabled = false; button.classList.remove("loading"); }
  }
}

// ── Starting the page ──────────────────────────────────────────────────────

async function start() {
  showMessageFromLink();
  let options = { login: false, google: false };
  try { options = await api("GET", "/auth/options"); } catch { /* an older server: no login */ }
  byId("google-button").hidden = !options.google;
  byId("google-divider").hidden = !options.google;
  try {
    me = await api("GET", "/me");
  } catch (error) {
    if (error.message !== "Please log in.") toast(error.message, "error");
    showLanding();  // not logged in: the front page first, with "Sign in" and "Get started"
    return;
  }
  if (location.hash === "#home") showLanding();
  else startStudio();
}

// ── 0. The front page and the theme ────────────────────────────────────────

function showLanding() {
  clearTimeout(pollTimer);
  byId("auth-screen").hidden = true;
  byId("app-screen").hidden = true;
  byId("landing-screen").hidden = false;
  // Someone already logged in (or no login needed) goes straight to the studio from here.
  document.querySelectorAll(".topbar .btn.text").forEach((button) => { button.hidden = Boolean(me); });
  document.querySelectorAll(".topbar .btn.primary").forEach((button) => {
    button.textContent = me ? "Open the studio" : "Get started";
  });
  window.scrollTo(0, 0);
}

/* "Sign in" and "Get started": the studio if they can already use it, otherwise the log-in card. */
function enter(mode) {
  if (me) {
    history.replaceState(null, "", location.pathname);
    startStudio();
    return;
  }
  showAuth();
  showAuthTab(mode);
}

function toggleTheme() {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("theme", theme);  // remembered in this browser
}

/* Google sends people back here with a word in the address when something went wrong. */
function showMessageFromLink() {
  const params = new URLSearchParams(location.search);
  if (params.get("login_error") === "google") banner("Google login did not work. Please try again.", "error");
  if (params.get("login_error") === "google_email") banner("Your Google account's email is not verified yet.", "error");
  if (location.search) history.replaceState(null, "", location.pathname + location.hash);  // tidy the address
}

// ── 1. Log in / sign up ────────────────────────────────────────────────────

function showAuth() {
  clearTimeout(pollTimer);
  clearTimeout(listTimer);
  byId("app-screen").hidden = true;
  byId("landing-screen").hidden = true;
  byId("auth-screen").hidden = false;
}

function showAuthTab(mode) {
  authMode = mode;
  byId("tab-login").classList.toggle("active", mode === "login");
  byId("tab-signup").classList.toggle("active", mode === "signup");
  byId("name-field").hidden = mode !== "signup";
  byId("auth-submit").textContent = mode === "signup" ? "Create my account" : "Log in";
  byId("auth-password").autocomplete = mode === "signup" ? "new-password" : "current-password";
}

/* Sign up or log in. Either way the server answers with a login token in a cookie (a JWT),
   so the person goes straight into the studio. */
function submitAuth(event) {
  event.preventDefault();
  const email = byId("auth-email").value.trim();
  const password = byId("auth-password").value;
  busy(byId("auth-submit"), async () => {
    if (authMode === "signup") {
      await api("POST", "/auth/signup", { email, password, name: byId("auth-name").value });
    } else {
      await api("POST", "/auth/login", { email, password });
    }
    byId("auth-password").value = "";
    byId("auth-banner").hidden = true;
    me = await api("GET", "/me");
    startStudio();
  }, (message) => banner(message, "error"));
  return false;
}

async function logOut() {
  try { await api("POST", "/auth/logout"); } catch { /* logged out anyway */ }
  me = null;
  current = null;
  byId("auth-password").value = "";
  banner("You are logged out.", "ok");
  showAuth();
}

// ── 2. The studio ──────────────────────────────────────────────────────────

async function startStudio() {
  restoreSidebar();
  byId("auth-screen").hidden = true;
  byId("landing-screen").hidden = true;
  byId("app-screen").hidden = false;
  try { costs = await api("GET", "/costs"); } catch { costs = {}; }
  drawMe();
  updateNewVideoHints();
  refreshList();
  openFromAddress();
}

function drawMe() {
  const mode = costs.real
    ? `Real mode · $${(costs.text_usd + costs.images_usd).toFixed(3)} on AI so far`
    : "Free mode · nothing is paid for";
  if (!me.login) {
    byId("me-box").innerHTML = `<div class="avatar">✦</div><div class="who"><strong>On this computer</strong><span>${mode}</span></div>`;
    return;
  }
  byId("me-box").innerHTML = `
    <div class="avatar">${esc(me.name.charAt(0).toUpperCase())}</div>
    <div class="who"><strong>${esc(me.name)}</strong><span>${esc(me.email)}</span>
      <span class="credits-line">✦ ${fmt(me.credits)} credits
        <button type="button" class="btn ghost" onclick="openShop()">Buy</button></span>
      <span>${mode}</span></div>
    <button type="button" class="btn ghost small" onclick="logOut()">Log out</button>`;
}

/* Credits change when a worker buys a clip, so they are asked for again with the history. */
async function refreshMe() {
  if (!me || !me.login) return;
  try {
    const now = await api("GET", "/me");
    if (now.credits !== me.credits) { me = now; drawMe(); updateNewVideoHints(); }
  } catch { /* try again next time */ }
}

function updateNewVideoHints() {
  const seconds = byId("new-seconds");
  // The plan has exactly the clips chosen, but a short video holds fewer: each clip is 5 s
  // (video_scene_range in core/planning/guardrails.py).
  const fit = Math.floor(seconds.value / CLIP_SECONDS);
  const clips = Math.min(Number(chosen("clips")), fit);
  const tooMany = Number(chosen("clips")) > fit ? `Only ${fit} clip${fit > 1 ? "s" : ""} fit in ${seconds.value} s. ` : "";
  byId("seconds-out").textContent = `${seconds.value} s`;
  byId("type-hint").textContent = chosen("video-type") === "advert"
    ? "Fast cuts, an energetic voice and a script that sells your product."
    : "A calm, narrated story.";
  // How far the slider's violet fill reaches (style.css, .slider uses --fill).
  const filled = ((seconds.value - seconds.min) / (seconds.max - seconds.min)) * 100;
  seconds.style.setProperty("--fill", `${filled}%`);
  byId("clips-hint").textContent = clips === 0
    ? "Every scene is a still picture with a gentle zoom."
    : `${tooMany}Exactly ${clips} moving clip${clips > 1 ? "s" : ""}; the other scenes are still pictures with a gentle zoom.`;
  byId("cost-hint").hidden = !costs.real;
  const total = CREDITS_PER_JOB + clips * CREDITS_PER_CLIP;
  let words = `${CREDITS_PER_JOB} credits for the video` + (clips ? ` + ${clips * CREDITS_PER_CLIP} for the clips` : "");
  if (me && me.login) {
    words += ` · you have ${fmt(me.credits)}`;
    if (me.credits < CREDITS_PER_JOB) words += ". Buy credits to start.";
    else if (me.credits < total) words += ". You can buy more for the clips when it asks.";
  }
  byId("cost-words").textContent = words;
}

/* The value of the ticked radio button in a group, e.g. chosen("style") -> "Anime". */
function chosen(name) {
  return document.querySelector(`input[name="${name}"]:checked`).value;
}

function createJob(event) {
  event.preventDefault();
  const button = event.submitter;
  busy(button, async () => {
    let job;
    try {
      job = await api("POST", "/jobs", {
        prompt: byId("new-prompt").value,
        seconds: Number(byId("new-seconds").value),
        video_clips: Number(chosen("clips")),
        style: chosen("style"),
        video_type: chosen("video-type"),
        font: byId("new-font").value,
      });
    } catch (error) {
      if (error.status === 402) openShop();  // not enough credits: show the packs straight away
      throw error;
    }
    byId("new-prompt").value = "";
    showJob(job);
    location.hash = `job=${job.id}`;
    refreshList();
  });
  return false;
}

async function refreshList() {
  clearTimeout(listTimer);
  try {
    jobs = await api("GET", "/jobs");
    drawList();
  } catch { /* try again next time */ }
  refreshMe();
  listTimer = setTimeout(refreshList, LIST_REFRESH_SECONDS * 1000);
}

/* The history, like a chat app: grouped by when each video last changed, filtered by the search box. */
function drawList() {
  const words = byId("history-search").value.trim().toLowerCase();
  const shown = jobs.filter((job) => !words || `${job.title || ""} ${job.prompt}`.toLowerCase().includes(words));
  if (!shown.length) {
    byId("job-list").innerHTML = `<p class="empty-list">${words ? "No video matches." : "Your videos will appear here."}</p>`;
    return;
  }
  let html = "";
  let lastGroup = "";
  for (const job of shown) {
    const group = dayGroup(job.updated_at);
    if (group !== lastGroup) {
      html += `<p class="group-title">${group}</p>`;
      lastGroup = group;
    }
    html += listItem(job);
  }
  byId("job-list").innerHTML = html;
}

function dayGroup(when) {
  const day = new Date(when);
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const daysAgo = Math.floor((today - new Date(day.getFullYear(), day.getMonth(), day.getDate())) / 86400000);
  if (daysAgo <= 0) return "Today";
  if (daysAgo === 1) return "Yesterday";
  if (daysAgo < 7) return "Previous 7 days";
  if (daysAgo < 30) return "Previous 30 days";
  return day.toLocaleDateString(undefined, { month: "long", year: "numeric" });
}

function listItem(job) {
  const [label, colour] = job.running ? ["Working", "work"] : STATUS[job.status] || [job.status, "ended"];
  const active = current && current.id === job.id ? " active" : "";
  return `<a class="job-item ${colour}${active}" href="#job=${esc(job.id)}" title="${esc(label)}">
      <span class="dot"></span>
      <span class="text"><span class="title" style="color:var(--ink)">${esc(job.title || job.prompt)}</span>
      <span class="when">${esc(label)} · ${ago(job.updated_at)}</span></span>
      <span class="actions-mini">
        <button type="button" class="mini-btn" title="Rename" onclick="renameJob(event, '${esc(job.id)}')">✎</button>
        <button type="button" class="mini-btn delete" title="Delete" onclick="deleteJob(event, '${esc(job.id)}')">🗑</button>
      </span></a>`;
}

async function renameJob(event, id) {
  event.preventDefault();  // the button sits inside the link: do not also open the video
  event.stopPropagation();
  const job = jobs.find((j) => j.id === id);
  const title = prompt("Name this video:", job.title || job.prompt.slice(0, 60));
  if (title === null || !title.trim()) return;
  try {
    const renamed = await api("POST", `/jobs/${encodeURIComponent(id)}/rename`, { title: title.trim().slice(0, 80) });
    if (current && current.id === id) showJob(renamed);
    refreshList();
  } catch (error) { toast(error.message, "error"); }
}

async function deleteJob(event, id) {
  event.preventDefault();
  event.stopPropagation();
  if (!confirm("Delete this video and all its files? This cannot be undone.")) return;
  try {
    await api("DELETE", `/jobs/${encodeURIComponent(id)}`);
    if (current && current.id === id) { history.replaceState(null, "", location.pathname); showWelcome(); }
    toast("Deleted.");
    refreshList();
  } catch (error) { toast(error.message, "error"); }
}

// ── Buying credits (api/payments.py) ───────────────────────────────────────

async function openShop() {
  byId("shop").hidden = false;
  byId("shop-packs").innerHTML = `<p class="muted">Loading…</p>`;
  try {
    const shop = await api("GET", "/credits");
    byId("shop-balance").textContent = `You have ${fmt(shop.credits)} credits.`;
    if (!shop.payments_ready) {
      byId("shop-packs").innerHTML = `<p class="banner warn">Payments are not set up yet: the person running
        CineMorph needs to add RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET.</p>`;
      return;
    }
    byId("shop-packs").innerHTML = shop.packs.map((pack) => `
      <div class="pack">
        <span class="amount">${fmt(pack.credits)} credits</span>
        <span class="small muted">about ${Math.floor(pack.credits / CREDITS_PER_CLIP)} video clips</span>
        <span class="price">₹${fmt(pack.price_inr)}</span>
        <button type="button" class="btn primary" onclick="buyPack('${esc(pack.id)}', this)">Buy</button>
      </div>`).join("");
  } catch (error) {
    byId("shop-packs").innerHTML = `<p class="banner error">${esc(error.message)}</p>`;
  }
}

function closeShop() { byId("shop").hidden = true; }

/* 1. ask our server for an order, 2. open Razorpay's own payment window, 3. send its receipt back to be checked. */
function buyPack(pack, button) {
  busy(button, async () => {
    const order = await api("POST", "/credits/order", { pack });
    await loadRazorpay();
    const checkout = new window.Razorpay({
      key: order.key_id, order_id: order.order_id, amount: order.amount, currency: order.currency,
      name: "CineMorph", description: `${order.credits} credits`,
      prefill: { name: order.name, email: order.email },
      theme: { color: "#7c5cf6" },
      handler: async (paid) => {
        try {
          const result = await api("POST", "/credits/verify", {
            order_id: paid.razorpay_order_id, payment_id: paid.razorpay_payment_id, signature: paid.razorpay_signature,
          });
          me.credits = result.credits;
          drawMe();
          updateNewVideoHints();
          closeShop();
          toast(`Thank you! ${fmt(result.added)} credits added. You now have ${fmt(result.credits)}.`);
          if (current) showJob(current);
        } catch (error) { toast(error.message, "error"); }
      },
      modal: { ondismiss: () => toast("Payment cancelled. Nothing was charged.") },
    });
    checkout.on("payment.failed", (failed) => toast(failed.error.description || "The payment failed.", "error"));
    checkout.open();
  });
}

/* Razorpay's checkout script, loaded the first time someone buys. */
function loadRazorpay() {
  if (window.Razorpay) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "https://checkout.razorpay.com/v1/checkout.js";
    script.onload = resolve;
    script.onerror = () => reject(new Error("Could not load Razorpay. Check the internet connection."));
    document.head.appendChild(script);
  });
}

/* The address ends in #job=ID when a video is open, so the back button and refresh work. */
function openFromAddress() {
  const match = location.hash.match(/job=([\w-]+)/);
  if (match) loadJob(match[1]);
  else showWelcome();
}
window.addEventListener("hashchange", () => {
  if (location.hash === "#home") { showLanding(); return; }
  if (!byId("landing-screen").hidden) return;  // a link inside the front page, like #features
  if (me) openFromAddress();
});

async function loadJob(id) {
  clearTimeout(pollTimer);
  try {
    showJob(await api("GET", `/jobs/${encodeURIComponent(id)}`));
  } catch (error) {
    if (error.message !== "Please log in.") { toast(error.message, "error"); showWelcome(); }
  }
}

function showJob(job) {
  clearTimeout(pollTimer);
  current = job;
  byId("main").innerHTML = jobHead(job) + stepper(job) + panelFor(job);
  stopMusicSample();
  showFontSample();
  document.querySelectorAll(".job-item").forEach((item) =>
    item.classList.toggle("active", item.getAttribute("href") === `#job=${job.id}`));
  // Look again in a moment while the director works, and also while the job says it is working but
  // nobody is on it (a worker stopped): the server soon marks it "interrupted", and Resume appears.
  if (job.running || WORKING.includes(job.status)) {
    pollTimer = setTimeout(() => { if (current && current.id === job.id) loadJob(job.id); }, POLL_SECONDS * 1000);
  }
}

/* Send a review answer for the open video, then show what the server says now.
   If the director is still finishing its last step (a few seconds), the answer is sent again by itself.
   If the video has moved on (another tab, or the director), the page shows where it is now. Any other
   refusal (e.g. too many clips) leaves the page alone, so nothing the person typed is lost. */
function act(path, body, button) {
  const id = current.id, statusShown = current.status;
  busy(button, async () => {
    let job;
    for (let attempt = 1; ; attempt++) {
      try {
        job = await api("POST", `/jobs/${encodeURIComponent(id)}${path}`, body || {});
        break;
      } catch (error) {
        const finishing = error.status === 409 && error.message.includes("still finishing");
        if (finishing && attempt < 6) { await new Promise((done) => setTimeout(done, 3000)); continue; }
        if (error.status === 409 && !finishing) {
          const now = await api("GET", `/jobs/${encodeURIComponent(id)}`).catch(() => null);
          if (now && now.status !== statusShown && current && current.id === id) showJob(now);
        }
        throw error;
      }
    }
    if (current && current.id === id) showJob(job);
    refreshList();
  });
}

// ── The adjustable sidebar ─────────────────────────────────────────────────
// Its width and whether it is hidden are kept in this browser (localStorage), so they stay after a refresh.

const SIDEBAR_MIN = 240;
const SIDEBAR_MAX = 560;

function setSidebarWidth(width) {
  const clamped = Math.round(Math.min(SIDEBAR_MAX, Math.max(SIDEBAR_MIN, width)));
  byId("app-screen").style.setProperty("--sidebar-width", `${clamped}px`);
  localStorage.setItem("sidebarWidth", clamped);
}

function setSidebarHidden(hidden) {
  byId("app-screen").classList.toggle("sidebar-hidden", hidden);
  localStorage.setItem("sidebarHidden", hidden ? "1" : "");
}

function restoreSidebar() {
  const width = Number(localStorage.getItem("sidebarWidth"));
  if (width) setSidebarWidth(width);
  setSidebarHidden(localStorage.getItem("sidebarHidden") === "1");
}

/* Drag the sidebar's edge: follow the mouse until the button is let go. */
function startResize(event) {
  event.preventDefault();
  const studio = byId("app-screen");
  studio.classList.add("resizing");
  const follow = (move) => setSidebarWidth(move.clientX);
  const stop = () => {
    studio.classList.remove("resizing");
    window.removeEventListener("mousemove", follow);
    window.removeEventListener("mouseup", stop);
  };
  window.addEventListener("mousemove", follow);
  window.addEventListener("mouseup", stop);
}

// ── The welcome page ───────────────────────────────────────────────────────

function showWelcome() {
  clearTimeout(pollTimer);
  current = null;
  const hello = me && me.login ? `Welcome, ${esc(me.name.split(" ")[0])}` : "Welcome";
  byId("main").innerHTML = `
    <section class="welcome">
      <p class="eyebrow">${hello}</p>
      <h1>What shall we<br><span class="grad">film today?</span></h1>
      <p class="lead">Describe a video on the left. It is planned, made and edited without stopping,
        then you watch it and change anything you like.</p>
      <div class="how">
        <div class="feature"><span class="tile"><svg><use href="#i-board"/></svg></span><h3>1 · Describe it</h3>
          <p class="small">Your product or idea, the length, and how many moving clips.</p></div>
        <div class="feature"><span class="tile"><svg><use href="#i-film"/></svg></span><h3>2 · Get the video</h3>
          <p class="small">Scenes, voice, subtitles and music, cut fast like an advert.</p></div>
        <div class="feature"><span class="tile"><svg><use href="#i-check"/></svg></span><h3>3 · Change anything</h3>
          <p class="small">Under each scene: a new picture, new words, a faster or slower line, clip or still.</p></div>
      </div>
      <h3>Need an idea?</h3>
      <div class="ideas">${IDEAS.map((idea) =>
        `<button type="button" class="idea" onclick="useIdea(this)">${esc(idea)}</button>`).join("")}</div>
    </section>`;
}

function useIdea(button) {
  byId("new-prompt").value = button.textContent;
  byId("new-prompt").focus();
}

// ── A video's page ─────────────────────────────────────────────────────────

function jobHead(job) {
  const [label, colour] = job.running ? ["Working", "work"] : STATUS[job.status] || [job.status, "ended"];
  const cancel = FINISHED.includes(job.status) ? ""
    : `<button type="button" class="btn danger small" onclick="cancelJob(this)">Cancel</button>`;
  return `
    <header class="job-head">
      <div>
        <p class="eyebrow">${esc(job.options.style_preset)} · ${job.options.duration_seconds} seconds</p>
        ${job.title ? `<h1>${esc(job.title)}</h1><p class="prompt-line">${esc(job.prompt)}</p>` : title(job.prompt)}
        <div class="chips">
          <span class="chip ${colour}"><span class="dot"></span>${esc(label)}</span>
          <span class="chip">Credits ${fmt(job.credits_spent)} of ${fmt(job.options.budget_credits)}</span>
          <span class="chip">Started ${ago(job.created_at)}</span>
        </div>
      </div>
      ${cancel}
    </header>`;
}

/* A short idea is the big title. A long one gets a smaller title cut to 3 lines; click it to read it all. */
function title(prompt) {
  if (prompt.length <= 90) return `<h1>${esc(prompt)}</h1>`;
  return `<h1 class="long" title="Click to show it all" onclick="this.classList.toggle('open')">${esc(prompt)}</h1>`;
}

/* Plan → Scenes → Film, with the current one highlighted. */
function stepper(job) {
  const status = ["needs_input", "interrupted"].includes(job.status) && job.resume_status ? job.resume_status : job.status;
  let step = 0;
  if (["scripting", "generating", "awaiting_media_review"].includes(status)) step = 1;
  if (["rendering", "awaiting_final_review"].includes(status)) step = 2;
  if (status === "done") step = 3;
  const names = ["The plan", "The scenes", "The film"];
  return `<ol class="stepper">${names.map((name, i) => {
    const state = i < step ? "done" : i === step ? "current" : "";
    return `<li class="${state}"><span class="circle">${i < step ? "✓" : i + 1}</span>${name}</li>`;
  }).join("")}</ol>`;
}

function panelFor(job) {
  if (job.running || WORKING.includes(job.status)) return workingPanel(job);
  if (job.status === "awaiting_plan_review") return planPanel(job);
  if (job.status === "awaiting_media_review") return mediaPanel(job);
  if (job.status === "awaiting_final_review") return finalPanel(job);
  if (job.status === "done") return donePanel(job);
  if (job.status === "needs_input" && job.over_budget_scene) return budgetPanel(job);
  if (["needs_input", "interrupted", "started"].includes(job.status)) return stoppedPanel(job);
  return endedPanel(job);
}

function workingPanel(job) {
  let progress = "";
  if (job.status === "generating" && job.scenes.length) {
    const scenes = job.scenes.map((scene) => {
      const colour = { ready: "done", approved: "done", failed: "failed", generating: "work" }[scene.status] || "";
      return `<span class="chip ${colour}"><span class="dot"></span>Scene ${scene.scene_index}</span>`;
    });
    scenes.push(`<span class="chip ${job.voice_file ? "done" : "work"}"><span class="dot"></span>Voice</span>`);
    progress = `<div class="progress-chips">${scenes.join("")}</div>`;
  }
  return `
    <section class="panel">
      <div class="card working">
        <div class="reel" aria-hidden="true"></div>
        <div>
          <h2>${WORKING_TEXT[job.status] || "Working…"}</h2>
          <p class="muted">This page updates by itself. You can leave and come back later.</p>
          ${progress}
        </div>
      </div>
    </section>`;
}

function planPanel(job) {
  const plan = job.plan;
  const style = plan.style_bible;
  const clips = plan.segments.filter((s) => s.type === "video").length;
  const cost = costs.real && clips
    ? `<p class="tiny cost">Approving buys ${clips} video clip(s): ${clips * CREDITS_PER_CLIP} credits.</p>` : "";
  return `
    <section class="panel">
      <div class="panel-head"><h2>Review 1 of 3 · The plan</h2>
        <p>Read the plan. Approve it, or say what to change and a new plan is made.</p></div>
      <dl class="card style-bible">
        <div><dt>Look</dt><dd>${esc(style.look)}</dd></div>
        ${style.characters ? `<div><dt>Characters</dt><dd>${esc(style.characters)}</dd></div>` : ""}
        ${style.world ? `<div><dt>World</dt><dd>${esc(style.world)}</dd></div>` : ""}
      </dl>
      <div class="scene-grid">${plan.segments.map((s) => `
        <article class="card scene">
          <div class="scene-top"><span class="num">${s.index}</span>${typePill(s.type)}
            <span class="muted small">${fmt(s.duration)} s</span></div>
          <p>${esc(s.prompt)}</p>
        </article>`).join("")}</div>
      ${cost}
      <div class="card actions">
        <button type="button" class="btn primary" onclick="act('/plan', {}, this)">Approve the plan</button>
        <form class="inline-form" style="flex:1" onsubmit="return sendPlanChanges(event)">
          <textarea id="plan-changes" rows="1" placeholder="…or say what to change, e.g. make scene 2 happen at night"></textarea>
          <button class="btn ghost">Ask for a new plan</button>
        </form>
      </div>
    </section>`;
}

function sendPlanChanges(event) {
  event.preventDefault();
  const changes = byId("plan-changes").value.trim();
  if (!changes) { toast("Say what to change first, or approve the plan."); return false; }
  act("/plan", { changes }, event.submitter);
  return false;
}

function mediaPanel(job) {
  const limit = job.media_review_round >= MAX_MEDIA_ROUNDS;
  const segments = Object.fromEntries(job.plan.segments.map((s) => [s.index, s]));
  const clipsNow = job.plan.segments.filter((s) => s.type === "video").length;
  const lines = Object.fromEntries(((job.script || {}).lines || []).map((l) => [l.scene_index, l.text]));
  let intro = "Leave a scene's box empty to approve it, or say what to change and it is made again.";
  if (limit) intro = `The scenes were remade ${MAX_MEDIA_ROUNDS} times, the most allowed. Keep them, use a still picture instead of a clip, or cancel.`;
  const round = job.media_review_round ? ` · round ${job.media_review_round + 1}` : "";
  const cost = costs.real && !limit
    ? `<p class="tiny cost">Remaking a video scene buys a new clip (${CREDITS_PER_CLIP} credits).</p>` : "";

  const cards = job.scenes.map((scene) => {
    const n = scene.scene_index;
    const segment = segments[n];
    const latest = scene.versions.length ? scene.versions[scene.versions.length - 1] : null;
    // Two boxes, two jobs: the picture box goes to the image or video AI, the narration box to the text AI.
    const what = segment.type === "video" ? "clip" : "picture";
    let choice = `<label class="field-label">Change the ${what}
        <textarea class="scene-note" data-scene="${n}" rows="2" placeholder="e.g. warmer light (empty = keep the ${what})"></textarea></label>`;
    if (limit) {
      choice = segment.type === "video" && scene.keyframe && !scene.is_fallback
        ? `<label class="check"><input type="checkbox" class="scene-still" data-scene="${n}">Use a still picture instead</label>` : "";
    } else if (segment.type === "image" && clipsNow < MAX_CLIPS && latest) {
      const price = costs.real ? ` <span class="muted small">(+${CREDITS_PER_CLIP} credits)</span>` : "";
      choice += `<label class="check"><input type="checkbox" class="scene-clip" data-scene="${n}">Make this a moving clip${price}</label>`;
    }
    const narration = lines[n] === undefined ? "" : narrationNote(n, segment.duration, lines[n]);
    return `
      <article class="card scene">
        ${media(job, latest)}
        <div class="scene-top"><span class="num">${n}</span>${typePill(segment.type)}
          <span class="muted small">${fmt(segment.duration)} s</span></div>
        ${scene.is_fallback ? `<p class="note warn">A still picture with a slow zoom stands in for the clip.</p>` : ""}
        ${scene.status === "approved" ? `<p class="note ok">Approved in an earlier round.</p>` : ""}
        ${choice}
        ${narration}
      </article>`;
  });
  return `
    <section class="panel">
      <div class="panel-head"><h2>Review 2 of 3 · The scenes${round}</h2><p>${intro}
        To change what is said, use the narration box: only that line is written and voiced again.</p></div>
      ${job.notice ? `<p class="banner warn">${esc(job.notice)}</p>` : ""}
      <div class="card"><p class="eyebrow">Narration</p>${media(job, job.voice_file, job.updated_at)}</div>
      <div class="scene-grid">${cards.join("")}</div>
      ${cost}
      <div class="actions">
        <button type="button" class="btn primary" onclick="sendSceneReview(this)">
          ${limit ? "Keep these scenes" : "Send my review"}</button>
      </div>
    </section>`;
}

function sendSceneReview(button) {
  const changes = {};
  document.querySelectorAll(".scene-note").forEach((box) => {
    if (box.value.trim()) changes[box.dataset.scene] = box.value.trim();
  });
  const narration_notes = {};
  document.querySelectorAll(".narration-note").forEach((box) => {
    if (box.value.trim()) narration_notes[box.dataset.scene] = box.value.trim();
  });
  const stills = [...document.querySelectorAll(".scene-still:checked")].map((box) => Number(box.dataset.scene));
  const clips = [...document.querySelectorAll(".scene-clip:checked")].map((box) => Number(box.dataset.scene));
  act("/scenes", { changes, stills, narration_notes, clips }, button);
}

/* Review 2: the words said now, and a box to say how to change them (the AI rewrites the line). */
function narrationNote(n, duration, text) {
  const [low, high] = wordRange(duration, n);
  return `<label class="field-label">Change the narration · ${low}–${high} words
      <span class="small muted">Now: “${esc(text)}”</span>
      <textarea class="narration-note" data-scene="${n}" rows="2"
        placeholder="e.g. calmer, or the exact words to say (empty = keep)"></textarea></label>`;
}

/* How many words a line of this many seconds may have: word_range in core/planning/guardrails.py. */
function wordRange(duration, scene) {
  const known = current && current.word_ranges && current.word_ranges[scene];
  if (known) return known;  // from the server: it knows how fast the voice talks
  const [least, most] = current && current.plan && current.plan.advert ? ADVERT_WORDS_PER_SECOND : WORDS_PER_SECOND;
  return [Math.ceil(duration * least), Math.floor(duration * most)];
}

/* The finished video, and every change in one place: the whole video's look at the top, then each
   scene with the same boxes as Review 2, plus a pace slider for its narration. One button sends it all
   (POST /change); only what changed is made again. */
function finalPanel(job) {
  const now = job.render_settings;
  const options = (values, chosen) => values.map((v) =>
    `<option value="${v}" ${v === chosen ? "selected" : ""}>${CHOICE_NAMES[v] || v}</option>`).join("");
  const cost = costs.real
    ? `<p class="tiny cost">A new or remade moving clip costs ${CREDITS_PER_CLIP} credits. Everything else is free.</p>` : "";
  return `
    <section class="panel">
      <div class="panel-head"><h2>Your video is ready</h2>
        <p>Watch it. Happy? Approve it. Or change anything below and press <strong>Make these changes</strong>:
          only what you change is made again.</p></div>
      ${job.notice ? `<p class="banner warn">${esc(job.notice)}</p>` : ""}
      ${finalVideo(job)}
      <div class="actions">
        <button type="button" class="btn sage" onclick="act('/final', {}, this)">Approve: it's done</button>
        ${downloadButton(job)}
      </div>

      <div class="card whole-video">
        <p class="eyebrow">The whole video</p>
        <label class="check fast-toggle"><input type="checkbox" id="fast-paced" ${now.fast_paced ? "checked" : ""}>
          <span><strong>Fast-paced</strong>
            <span class="small muted">Quick cuts, punchy zooms and captions a few words at a time${job.plan.advert ? "" : ", and a quicker voice"}.</span></span></label>
        <div class="toggles">
          <label class="check"><input type="checkbox" id="film-look" ${now.film_look ? "checked" : ""}>
            <span><strong>Film look</strong> <span class="small muted">light grain, soft vignette, calmer colours: looks filmed, less AI</span></span></label>
          <label class="check"><input type="checkbox" id="music-on" ${now.music ? "checked" : ""}>
            <span><strong>Background music</strong> <span class="small muted">${MUSIC_NOTE}</span></span></label>
        </div>
        <div class="settings-grid">
          <label>Music volume <output id="music-out">${Math.round(now.music_volume * 100)}</output>
            <input id="music-volume" type="range" min="0" max="60" value="${Math.round(now.music_volume * 100)}"
                   oninput="byId('music-out').textContent = this.value"></label>
          <label>Music style${job.plan.music_style ? ` <span class="muted small">(the AI chose ${esc(CHOICE_NAMES[job.plan.music_style] || job.plan.music_style)})</span>` : ""}
            <span class="with-button"><select id="music-style" onchange="stopMusicSample()">${options(MUSIC_STYLES, now.music_style || "auto")}</select>
              <button type="button" class="btn ghost small" id="music-listen" onclick="playMusicSample()">▶ Listen</button></span></label>
          <label>Subtitle font <select id="sub-font" onchange="showFontSample()">${options(FONTS, now.font)}</select></label>
          <div class="font-sample" id="font-sample" aria-label="How the subtitles will look">Made to stand out</div>
          <label>Subtitle size <output id="font-out">${now.font_size}</output>
            <input id="font-size" type="range" min="32" max="96" value="${now.font_size}"
                   oninput="byId('font-out').textContent = this.value"></label>
          <label>Subtitle position <select id="sub-position">${options(["bottom", "center", "top"], now.subtitle_position)}</select></label>
          <label>Between scenes <select id="transition">${options(TRANSITIONS, now.transition)}</select></label>
          <label>Pictures move <select id="motion">${options(MOTIONS, now.motion)}</select></label>
        </div>
        <form class="inline-form" onsubmit="return adjustByWords(event)">
          <textarea id="adjust-words" rows="1" placeholder="…or say it in words, e.g. bigger subtitles at the top in Anton"></textarea>
          <button class="btn ghost">Apply now</button>
        </form>
      </div>

      <div class="panel-head"><h3>Scene by scene</h3>
        <p>Leave a box empty to keep it. To change the words, say how (“more excited”) or type the exact words.</p></div>
      <div class="scene-grid">${finalSceneCards(job)}</div>
      ${cost}
      <div class="actions">
        <button type="button" class="btn primary" onclick="sendFinalChanges(this)">Make these changes</button>
      </div>
    </section>`;
}

/* One card per scene, laid out like Review 2: what it shows, a box to change it, a checkbox to turn a clip into
   a still picture (or back), and the narration with a box to change it and a slider for its pace. */
function finalSceneCards(job) {
  const segments = Object.fromEntries(job.plan.segments.map((s) => [s.index, s]));
  const lines = Object.fromEntries(((job.script || {}).lines || []).map((l) => [l.scene_index, l]));
  const clipsNow = job.plan.segments.filter((s) => s.type === "video").length;
  // &nbsp;: a .check label is a flex row, where a plain space before the <span> disappears.
  const price = costs.real ? `<span class="muted small">&nbsp;(+${CREDITS_PER_CLIP} credits)</span>` : "";
  return job.scenes.map((scene) => {
    const n = scene.scene_index;
    const segment = segments[n];
    const line = lines[n];
    const latest = scene.versions.length ? scene.versions[scene.versions.length - 1] : null;
    const showsClip = segment.type === "video" && !scene.is_fallback;
    const what = showsClip ? "clip" : "picture";
    let swap = "";
    if (showsClip) {
      swap = `<label class="check"><input type="checkbox" class="scene-still" data-scene="${n}">
        Turn it into a still picture<span class="muted small">&nbsp;(free)</span></label>`;
    } else if (latest && (segment.type === "video" || clipsNow < MAX_CLIPS)) {
      swap = `<label class="check"><input type="checkbox" class="scene-clip" data-scene="${n}">
        Turn it into a moving clip${price}</label>`;
    }
    return `
      <article class="card scene">
        ${media(job, latest)}
        <div class="scene-top"><span class="num">${n}</span>${typePill(showsClip ? "video" : "image")}
          <span class="muted small">${fmt(segment.duration)} s</span></div>
        <label class="field-label">Change the ${what}
          <textarea class="scene-note" data-scene="${n}" rows="2" placeholder="e.g. warmer light (empty = keep the ${what})"></textarea></label>
        ${swap}
        ${line ? narrationNote(n, segment.duration, line.text) : ""}
        ${line && !job.plan.advert ? paceSlider(n, line.speed || 1) : ""}  <!-- an advert has one fixed pace -->
      </article>`;
  }).join("");
}

/* How fast a line is spoken: MIN_LINE_SPEED to MAX_LINE_SPEED in shared/config.py. */
function paceSlider(n, speed) {
  return `<label class="field-label pace">Narration pace <output id="pace-out-${n}">${paceText(speed)}</output>
      <input type="range" class="pace-slider" data-scene="${n}" data-original="${speed}"
             min="${LINE_SPEED[0]}" max="${LINE_SPEED[1]}" step="0.05" value="${speed}"
             oninput="byId('pace-out-${n}').textContent = paceText(Number(this.value))">
      <span class="slider-ends"><span>Slower</span><span>Faster</span></span></label>`;
}

function paceText(speed) {
  return speed === 1 ? "normal" : `${speed.toFixed(2)}×`;
}

/* ▶ Listen: 12 seconds of the chosen music style, as this video would get it (made on the server, free). */
let musicSample = null;
function playMusicSample() {
  const button = byId("music-listen");
  if (musicSample && !musicSample.paused) { stopMusicSample(); return; }
  const style = byId("music-style").value;
  musicSample = new Audio(`/api/jobs/${encodeURIComponent(current.id)}/music/${style}`);
  musicSample.volume = 0.6;
  button.textContent = "… Loading";
  musicSample.onplaying = () => { button.textContent = "■ Stop"; };
  musicSample.onended = () => { button.textContent = "▶ Listen"; };
  musicSample.onerror = () => { button.textContent = "▶ Listen"; toast("That music sample could not be played.", "error"); };
  musicSample.play().catch(() => { button.textContent = "▶ Listen"; });
}

function stopMusicSample() {
  if (musicSample) { musicSample.pause(); musicSample = null; }
  const button = byId("music-listen");
  if (button) button.textContent = "▶ Listen";
}

/* The subtitle font, shown the way the video draws it: white with a black outline.
   Each font file is loaded from the server once (GET /api/fonts/<name>). */
const loadedFonts = {};
function showFontSample() {
  const box = byId("font-sample");
  if (!box) return;
  const name = byId("sub-font").value;
  if (!(name in loadedFonts)) {
    loadedFonts[name] = new FontFace(`Sample ${name}`, `url(/api/fonts/${encodeURIComponent(name)})`).load()
      .then((face) => { document.fonts.add(face); return true; })
      .catch(() => false);  // e.g. "Classic" without its own file: a plain system font, as in the video
  }
  loadedFonts[name].then((ok) => {
    box.style.fontFamily = ok ? `"Sample ${name}", sans-serif` : "Arial, sans-serif";
  });
}

/* The whole video's settings as chosen on the page (the rest stay as they are). */
function chosenSettings() {
  const now = current.render_settings;
  const volume = Number(byId("music-volume").value) / 100;
  return {
    ...now,
    fast_paced: byId("fast-paced").checked,
    film_look: byId("film-look").checked,
    music: byId("music-on").checked,
    music_style: byId("music-style").value,
    // Between voice lines the music is louder: about 2.3 times, as with the defaults (0.3 and 0.7).
    music_volume: volume,
    music_volume_gaps: Math.abs(volume - now.music_volume) < 0.005 ? now.music_volume_gaps : Math.min(1, volume * GAPS_LOUDER),
    font: byId("sub-font").value,
    font_size: Number(byId("font-size").value),
    subtitle_position: byId("sub-position").value,
    transition: byId("transition").value,
    motion: byId("motion").value,
  };
}

function sendFinalChanges(button) {
  const changes = {}, narration_notes = {}, speeds = {};
  document.querySelectorAll(".scene-note").forEach((box) => {
    if (box.value.trim()) changes[box.dataset.scene] = box.value.trim();
  });
  document.querySelectorAll(".narration-note").forEach((box) => {
    if (box.value.trim()) narration_notes[box.dataset.scene] = box.value.trim();
  });
  document.querySelectorAll(".pace-slider").forEach((slider) => {
    if (Number(slider.value) !== Number(slider.dataset.original)) speeds[slider.dataset.scene] = Number(slider.value);
  });
  const ticked = (selector) => [...document.querySelectorAll(`${selector}:checked`)].map((box) => Number(box.dataset.scene));
  const clips = ticked(".scene-clip"), stills = ticked(".scene-still");
  const settings = chosenSettings();
  const settingsChanged = JSON.stringify(settings) !== JSON.stringify(current.render_settings);
  const sceneChanges = Object.keys(changes).length + Object.keys(narration_notes).length
    + Object.keys(speeds).length + clips.length + stills.length;
  if (!sceneChanges && !settingsChanged) { toast("Change something first: the whole video above, or a scene."); return; }
  act("/change", { changes, narration_notes, speeds, clips, stills, settings }, button);
}

function adjustByWords(event) {
  event.preventDefault();
  const request = byId("adjust-words").value.trim();
  if (request) act("/adjust-text", { request }, event.submitter);
  return false;
}

function donePanel(job) {
  return `
    <section class="panel">
      <div class="celebrate"><div class="big">🎉</div><h2>Your film is ready</h2>
        <p class="muted">Download it, or make another one from the left.</p></div>
      ${finalVideo(job)}
      <div class="actions">${downloadButton(job, "primary")}
        <button type="button" class="btn ghost" onclick="act('/reopen', {}, this)">Edit it again</button>
        <button type="button" class="btn ghost" onclick="byId('new-prompt').focus()">Make another video</button></div>
      <p class="small muted">Edit it again: change the music, words, pictures or anything else. Free until you
        ask for a new moving clip.</p>
    </section>`;
}

/* A new clip would go over this video's own spending limit (16 credits per clip chosen when it was made),
   or the person's account has too few credits. The message says which. */
function budgetPanel(job) {
  const n = job.over_budget_scene;
  const scene = job.scenes.find((s) => s.scene_index === n);
  const made = scene && scene.versions.length ? scene.versions[scene.versions.length - 1] : null;
  const shortOfCredits = me && me.login && costs.real && me.credits < CREDITS_PER_CLIP;
  const keep = made
    ? `<div class="card choice">${media(job, made)}<h3>Keep the clip I have</h3>
         <p class="small muted">Forget the change. Free.</p>
         <button type="button" class="btn primary" onclick="act('/budget', {choice: 'keep'}, this)">Keep it</button></div>`
    : "";
  const buy = shortOfCredits
    ? `<p class="small muted">You have ${fmt(me.credits)} credits; a clip needs ${CREDITS_PER_CLIP}. Buy a pack, then come back here.</p>
       <button type="button" class="btn primary" onclick="openShop()">Buy credits</button>`
    : `<p class="small muted">Uses ${CREDITS_PER_CLIP} credits${job.credits_needed ? ` and raises this video's limit by ${fmt(job.credits_needed)}` : ""}.</p>
       <button type="button" class="btn ghost" onclick="act('/budget', {choice: 'buy'}, this)">Buy it (${CREDITS_PER_CLIP} credits)</button>`;
  return `
    <section class="panel">
      <div class="panel-head"><h2>Scene ${n} needs a new clip</h2>
        <p>${esc(job.last_error || "")} Nothing has been bought yet. What would you like?</p></div>
      <div class="choices">
        ${keep}
        <div class="card choice"><div class="media empty">🖼️</div><h3>Use a new picture instead</h3>
          <p class="small muted">A still picture with a gentle zoom, made from your change. Free.</p>
          <button type="button" class="btn ghost" onclick="act('/budget', {choice: 'picture'}, this)">Make a picture</button></div>
        <div class="card choice"><div class="media empty">🎬</div><h3>Buy a new clip</h3>${buy}</div>
      </div>
    </section>`;
}

/* The video stopped: what happened in plain words (job.problem, from api/problems.py) and one clear next step.
   The technical reason is folded away under "Technical details". */
function stoppedPanel(job) {
  const problem = job.problem || { title: "Planning has not finished", message: "Nothing made so far is lost.",
                                   tip: "Press Resume to carry on.", action: "resume", details: job.last_error || "" };
  return `<section class="panel">${problemCard(problem, job)}</section>`;
}

function problemCard(problem, job) {
  const buttons = {
    resume: `<button type="button" class="btn primary" onclick="act('/resume', {}, this)">Resume</button>
             <button type="button" class="btn ghost" onclick="cancelJob(this)">Stop this video</button>`,
    shop: `<button type="button" class="btn primary" onclick="openShop()">Buy credits</button>
           <button type="button" class="btn ghost" onclick="act('/resume', {}, this)">Resume</button>`,
    new: `<button type="button" class="btn primary" onclick="byId('new-prompt').focus()">Start a new video</button>`,
  }[problem.action] || "";
  const made = job.scenes.filter((s) => s.versions.length).length;
  const kept = made && problem.action !== "new"
    ? `<p class="small muted">Kept so far: ${made} of ${job.scenes.length} scenes${job.voice_file ? " and the voice" : ""}.</p>` : "";
  return `
    <div class="card problem">
      <div class="problem-icon" aria-hidden="true">!</div>
      <div class="problem-body">
        <h2>${esc(problem.title)}</h2>
        <p>${esc(problem.message)}</p>
        <p class="problem-tip"><strong>What to do:</strong> ${esc(problem.tip)}</p>
        ${kept}
        <div class="actions">${buttons}</div>
        ${problem.details ? `<details class="tech-details"><summary>Technical details</summary>
          <pre class="error-box">${esc(problem.details)}</pre></details>` : ""}
      </div>
    </div>`;
}

function endedPanel(job) {
  const words = { cancelled: "This video was cancelled.", expired: "Nobody reviewed this video for a day, so it expired.",
                  failed: "This video could not be made." }[job.status] || `This video is ${esc(job.status)}.`;
  if (job.problem) return `<section class="panel">${problemCard(job.problem, job)}</section>`;
  return `
    <section class="panel">
      <div class="panel-head"><h2>${words}</h2><p>Start a new one from the left.</p></div>
      ${job.last_error ? `<details class="tech-details"><summary>Technical details</summary>
        <pre class="error-box">${esc(job.last_error)}</pre></details>` : ""}
      ${job.final_videos.length ? finalVideo(job) : ""}
    </section>`;
}

function cancelJob(button) {
  if (confirm("Stop this video? Its files are kept.")) act("/cancel", {}, button);
}

// ── Small helpers ──────────────────────────────────────────────────────────

function fileUrl(job, path, stamp) {
  const parts = path.split("/").map(encodeURIComponent).join("/");
  return `/api/jobs/${encodeURIComponent(job.id)}/files/${parts}` + (stamp ? `?v=${encodeURIComponent(stamp)}` : "");
}

/* A picture, clip or voice of the job (the login cookie lets the browser load it). */
function media(job, path, stamp) {
  if (!path) return `<div class="media empty">Not made yet</div>`;
  const url = fileUrl(job, path, stamp);
  if (path.endsWith(".mp4")) return `<video class="media" controls preload="metadata" src="${url}"></video>`;
  if (path.endsWith(".wav")) return `<audio controls preload="none" src="${url}"></audio>`;
  return `<img class="media" loading="lazy" src="${url}" alt="">`;
}

function finalVideo(job) {
  const path = job.final_videos[job.final_videos.length - 1];
  return `<video class="player" controls preload="metadata" src="${fileUrl(job, path)}"></video>`;
}

function downloadButton(job, kind = "ghost") {
  const path = job.final_videos[job.final_videos.length - 1];
  return `<a class="btn ${kind}" href="${fileUrl(job, path)}" download="cinemorph_${esc(job.id)}.mp4">Download</a>`;
}

function typePill(type) {
  return type === "video" ? `<span class="pill video">Video clip</span>` : `<span class="pill image">Picture</span>`;
}

function esc(text) {
  return String(text ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function fmt(number) {
  return Number(number).toLocaleString(undefined, { maximumFractionDigits: 1 });
}

function ago(when) {
  const seconds = (Date.now() - new Date(when).getTime()) / 1000;
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)} h ago`;
  return new Date(when).toLocaleDateString();
}

function byId(id) { return document.getElementById(id); }

function banner(message, kind) {
  const box = byId("auth-banner");
  box.className = `banner ${kind}`;
  box.textContent = message;
  box.hidden = false;
}

function toast(message, kind = "") {
  const box = byId("toast");
  box.className = `toast ${kind}`;
  box.textContent = message;
  box.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { box.hidden = true; }, 5000);
}

/* The landing page's film plays silently on a loop. */
if (matchMedia("(prefers-reduced-motion: reduce)").matches) {  // no moving picture unless asked for
  const video = byId("hero-video");
  if (video) { video.removeAttribute("autoplay"); video.pause(); }
}

start();
