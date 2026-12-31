// Recording: turns what the browser records into a small WAV file that the server understands.
const RATE = 16000;
const MAX_SECONDS = 25;

export const canRecord = Boolean(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);

/** Start recording. Returns a function that stops it. done(blob) runs once, after a stop or 25 seconds. */
export async function record(done) {
  const stream = await navigator.mediaDevices.getUserMedia({audio: true});
  const parts = [], recorder = new MediaRecorder(stream);
  const timer = setTimeout(() => recorder.stop(), MAX_SECONDS * 1000);
  recorder.ondataavailable = event => parts.push(event.data);
  recorder.onstop = () => {
    clearTimeout(timer);
    stream.getTracks().forEach(track => track.stop());
    done(new Blob(parts, {type: recorder.mimeType}));
  };
  recorder.start();
  return () => recorder.state === "recording" && recorder.stop();
}

export async function toWav(blob) {
  const context = new AudioContext();
  const sound = await context.decodeAudioData(await blob.arrayBuffer());
  context.close();

  const offline = new OfflineAudioContext(1, Math.ceil(sound.duration * RATE), RATE);
  const source = offline.createBufferSource();
  source.buffer = sound;
  source.connect(offline.destination);
  source.start();
  const samples = (await offline.startRendering()).getChannelData(0);

  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const label = (at, text) => [...text].forEach((letter, n) => view.setUint8(at + n, letter.charCodeAt(0)));
  label(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); label(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, RATE, true); view.setUint32(28, RATE * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  label(36, "data"); view.setUint32(40, samples.length * 2, true);

  let loudest = 0;
  samples.forEach((value, n) => {
    loudest = Math.max(loudest, Math.abs(value));
    view.setInt16(44 + n * 2, Math.max(-1, Math.min(1, value)) * 32767, true);
  });
  return {wav: view.buffer, seconds: sound.duration, loudest};
}
