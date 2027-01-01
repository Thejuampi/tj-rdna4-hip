export const title = "DFlash durante una solicitud con imagen";
export function state({phase, route}) {
  if (phase === "admission") return {http:"HTTP con dos slots", direct:"API directa con dos slots", single:"Un slot"}[route];
  if (phase === "shed") return route === "single" ? "Sin DFlash al preparar KV" : "Sin DFlash al admitir";
  if (phase === "running" && route === "single") return "Decodificación individual";
  return {
    ready:"Imagen lista con DFlash", refused:"Solicitud detenida con DFlash", running:"Decodificación por lotes",
    done:"Respuesta con DFlash", slow:"Primer paso lento", recheck:"Revisión de memoria", watchdog:"Sin DFlash por latencia",
  }[phase];
}
export function step(action, from, to) {
  if (from.phase === "ready") return {http:"vía servidor", direct:"vía motor", single:"vía individual"}[to.route];
  return {
    Pressure:"falta memoria tras limpiar", Admit:"hay margen", FirstSlow:"primer retardo",
    SecondSlow:"segundo retardo", Enough:"hay margen", Low:"persiste la presión",
    Complete:"finaliza", Stop:"fin",
  }[action] ?? action;
}
