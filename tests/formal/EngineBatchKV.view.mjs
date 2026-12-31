export const title = "Two-slot KV ownership and publication";
export function state({mode, x}) {
  if (mode === "switch") return x.barrier ? "Draining model" : "Model epoch " + x.epoch;
  if (mode === "joined" || mode === "pool" || mode === "commit") return mode + " · " + x.phase[0] + " / " + x.phase[1];
  return mode + " · " + x.phase;
}
export function step(action, from, to) {
  if (to.mode === "switch") return to.x.epoch !== from.x.epoch ? "switch model" : "advance queue";
  return action;
}
