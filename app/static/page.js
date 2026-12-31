import {WORDS} from "./words.js";
import {canRecord, record, toWav} from "./voice.js";

const $ = id => document.getElementById(id);
const DESKS = ["reception", "advisor", "registration"];

let lang = location.pathname.startsWith("/ar") ? "ar" : "en";
let session = null, desk = "reception", busy = false, statusKey = canRecord ? null : "mic_unsupported";
const messages = [{who: "reception", welcome: true}];

const words = () => WORDS[lang];
const isArabic = text => /[\u0600-\u06FF]/.test(text);

// ---------- Drawing ----------

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

/** One message, with the agents' steps in the margin. */
function row({who, text, error, welcome, steps = []}) {
  const article = make("article", `row ${who}`), said = make("div", "said"), notes = make("ul", "notes");
  const content = welcome ? words().welcome : error ? words().errors[error] : text;
  // A message keeps the direction of its own language, whichever language the page is in.
  said.dir = isArabic(content) ? "rtl" : "ltr";
  said.lang = isArabic(content) ? "ar" : "en";
  const name = make("span", "who", words().who[who]);
  name.lang = lang;
  said.append(name, make("p", "", content));

  if (welcome) notes.append(make("li", "", words().margin));
  if (welcome && messages.length === 1) said.append(samples());
  for (const step of steps) notes.append(note(step));
  article.append(said, notes);
  return article;
}

function note({agent, tool, ok, facts, code}) {
  const tell = words().steps[tool.startsWith("transfer_to_") ? "transfer" : tool];
  const text = ok
    ? tell(words().who[agent], facts, words().who)
    : words().stopped + (words().rules[code] ?? words().rules.invalid);
  const item = make("li", ok ? "" : "stop", text);
  item.title = tool;
  return item;
}

function samples() {
  const list = make("div");
  list.id = "samples";
  for (const text of words().samples) {
    const button = make("button", "", text);
    button.type = "button";
    button.onclick = () => send(text);
    list.append(button);
  }
  return list;
}

function add(message) {
  $("samples")?.remove();
  messages.push(message);
  $("log").append(row(message));
  $("log").scrollTop = $("log").scrollHeight;
}

function status(key) {
  statusKey = key;
  $("status").textContent = key ? words().status[key] ?? words().errors[key] ?? words().errors.other : "";
}

function serve(agent) {
  desk = agent;
  $("desks").style.setProperty("--desk", DESKS.indexOf(agent));
  DESKS.forEach((name, n) => {
    const sign = $("desks").children[n];
    if (name === agent) sign.setAttribute("aria-current", "true");
    else sign.removeAttribute("aria-current");
  });
}

/** Draw everything in the current language. */
function draw() {
  const other = lang === "ar" ? "en" : "ar";
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  document.title = words().title;
  for (const node of document.querySelectorAll("[data-word]")) node.textContent = words()[node.dataset.word];
  $("switch").textContent = words().other;
  $("switch").lang = other;
  $("switch").href = other === "ar" ? "/ar" : "/";
  $("text").placeholder = words().type;
  $("text").setAttribute("aria-label", words().message);
  $("desks").setAttribute("aria-label", words().serving);
  $("desks").replaceChildren(...DESKS.map(name => {
    const sign = make("li"), second = make("span", "", WORDS[other].who[name]);
    second.lang = other;
    sign.append(make("b", "", words().who[name]), second);
    return sign;
  }));
  serve(desk);
  micButton();
  status(statusKey);
  $("log").replaceChildren(...messages.map(row));
  $("log").scrollTop = messages.length > 1 ? $("log").scrollHeight : 0;
}

// Changing the language keeps the conversation.
$("switch").addEventListener("click", event => {
  if (event.ctrlKey || event.metaKey || event.shiftKey) return;
  event.preventDefault();
  lang = lang === "ar" ? "en" : "ar";
  history.replaceState(null, "", lang === "ar" ? "/ar" : "/");
  draw();
});

// ---------- Talking to the server ----------

/** Its message is a key in words().errors. */
class Problem extends Error {}

async function ask(path, body, type = "application/json") {
  let answer;
  try {
    answer = await fetch(path, {method: "POST", headers: {"Content-Type": type}, body});
  } catch {
    throw new Problem("offline");
  }
  if (answer.ok) return answer;
  const data = await answer.json().catch(() => ({}));
  throw new Problem(data.detail in words().errors ? data.detail : "other");
}

const keyOf = error => (error instanceof Problem ? error.message : "other");

async function send(text, spoken = false) {
  text = text.trim();
  if (!text || busy) return;
  silence();
  busy = true;
  $("send").disabled = true;
  $("text").value = "";
  add({who: "me", text});
  status("thinking");
  let reply = null;
  try {
    reply = await (await ask("/api/chat", JSON.stringify({message: text, session_id: session}))).json();
    session = reply.session_id;
    serve(reply.agent);
    add({who: reply.agent, text: reply.reply, steps: reply.trace});
  } catch (error) {
    add({who: "notice", error: keyOf(error)});
    $("text").value = text;
  }
  busy = false;
  $("send").disabled = false;
  status(null);
  if (!spoken) $("text").focus();
  if (reply && (spoken || $("aloud").checked)) speak(reply);
}

$("form").addEventListener("submit", event => {
  event.preventDefault();
  send($("text").value);
});

// ---------- Spoken replies ----------

const player = new Audio();
const NO_SOUND = "data:audio/wav;base64,UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAAAAA==";
let turn = 0;  // goes up whenever something newer should silence the current reply

function silence() {
  turn++;
  player.pause();
  window.speechSynthesis?.cancel();
}

/** Use the natural voice from the server, or this device's own voice if that fails. */
async function speak({reply, agent, speech_ticket}) {
  silence();
  const mine = turn;
  status("voice");
  try {
    const sound = await ask("/api/speak", JSON.stringify({text: reply, agent, ticket: speech_ticket}));
    const url = URL.createObjectURL(await sound.blob());
    if (mine !== turn) return URL.revokeObjectURL(url);
    player.onended = () => URL.revokeObjectURL(url);
    player.src = url;
    await player.play();
    status(null);
  } catch {
    if (mine !== turn) return;
    if (!window.speechSynthesis) return status(null);
    status("device");
    const say = new SpeechSynthesisUtterance(reply);
    say.lang = isArabic(reply) ? "ar-EG" : "en-US";
    speechSynthesis.speak(say);
  }
}

// ---------- Voice input ----------

let stopRecording = null;

function micButton() {
  $("mic").setAttribute("aria-pressed", String(Boolean(stopRecording)));
  $("mic").textContent = stopRecording ? words().stop : words().speak;
}

async function understand(blob) {
  stopRecording = null;
  micButton();
  $("mic").disabled = true;
  status("writing");
  try {
    const {wav, seconds, loudest} = await toWav(blob).catch(() => { throw new Problem("bad_audio"); });
    if (seconds < 0.4) throw new Problem("too_short");
    if (loudest < 0.01) throw new Problem("silent");
    const {text} = await (await ask(`/api/transcribe?lang=${lang}`, wav, "audio/wav")).json();
    if (!text) throw new Problem("no_words");
    status(null);
    await send(text, true);
  } catch (error) {
    status(keyOf(error));
  }
  $("mic").disabled = false;
}

$("mic").onclick = async () => {
  if (stopRecording) return stopRecording();
  if (busy) return;
  silence();
  player.src = NO_SOUND;
  player.play().catch(() => {});  // lets phones play the reply later
  $("mic").disabled = true;
  try {
    stopRecording = await record(understand);
    status("listening");
  } catch (error) {
    status({NotAllowedError: "mic_blocked", NotFoundError: "mic_missing"}[error.name] ?? "mic_used");
  }
  $("mic").disabled = false;
  micButton();
};

$("mic").disabled = !canRecord;
draw();
