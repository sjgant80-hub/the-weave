// codec.mjs — typed arrays to base64 and back, exact (the bytes of the array, nothing rounded), for the bundle and the carried state.
// btoa/atob are in every browser and in Node 16+. Pure and total: a bad input yields null.
const CH = 0x2000;
/** enc(typed) → base64 of the array's bytes */
export function enc(a) {
  if (!ArrayBuffer.isView(a)) return null;
  const u = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let s = '';
  for (let i = 0; i < u.length; i += CH) s += String.fromCharCode.apply(null, u.subarray(i, i + CH));
  return btoa(s);
}
/** dec(str, Type) → a new typed array of Type from base64 (null when the text is not base64 or not a whole number of elements) */
export function dec(str, Type) {
  if (typeof str !== 'string' || !Type || !Type.BYTES_PER_ELEMENT) return null;
  let s;
  try { s = atob(str); } catch { return null; }
  if (s.length % Type.BYTES_PER_ELEMENT !== 0) return null;
  const u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Type(u.buffer);
}
