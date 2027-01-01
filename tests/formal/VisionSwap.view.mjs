export const title="Intercambio de pesos y recuperación";
export function state({phase}) {
  return {queued:"En cola",probe:"Acceso exclusivo",copy:"Copiando matrices a RAM",encoder:"Proyector en GPU",return:"Restaurando texto",blocked:"Respaldo pendiente",ready:"Texto disponible",stopped:"Solicitud descartada",decoding:"Generación"}[phase];
}
export function step(a,from,to) {
 return {Start:"ambos slots libres",Hit:"imagen en caché",Fence:"invalida grafos",Activate:from.phase==="probe"?"hay VRAM libre":"hay espacio tras la copia",Abort:from.phase==="encoder"?"libera Vulkan tras éxito o error":"falla la preparación",Encode:"libera Vulkan tras éxito o error",FailRestore:"falla copia o verificación",Retry:"otra solicitud reintenta",Release:to.cancelled?"error o cancelación":"pesos completos",Launch:"usa grafos válidos",End:"fin",FinishText:"termina texto",Copy:"guarda una matriz",Disconnect:"se desconecta el cliente",Restore:"verifica una matriz"}[a]??a;
}
