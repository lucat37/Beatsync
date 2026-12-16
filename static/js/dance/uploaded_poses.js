// The upload endpoint sends a timestamp and 17 (x, y, confidence) triples per row.
// Keep long recordings packed. Expand only the small window around the replay cursor.
export function decodeUploadedPoses(encoded) {
  let binary;
  try {
    binary = atob(encoded);
  } catch {
    throw new Error("복습할 관절 기록을 읽지 못했어요.");
  }
  const bytes = new Uint8Array(binary.length);
  // Avoid building an array of individual characters for large duet recordings.
  for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  binary = "";
  const data = new DataView(bytes.buffer);
  const rowBytes = (1 + 17 * 3) * 4;
  if (!data.byteLength || data.byteLength % rowBytes) {
    throw new Error("복습할 관절 기록을 읽지 못했어요.");
  }
  const recent = new Map();
  function readPoints(row) {
    let points = recent.get(row);
    if (!points) {
      points = Array.from({ length: 17 }, (_, joint) => {
        const offset = row + 4 + joint * 12;
        return [data.getFloat32(offset, true), data.getFloat32(offset + 4, true), data.getFloat32(offset + 8, true)];
      });
      if (recent.size >= 32) recent.delete(recent.keys().next().value);
      recent.set(row, points);
    }
    return points;
  }
  let previousTime = -Infinity;
  return Array.from({ length: data.byteLength / rowBytes }, (_, index) => {
    const row = index * rowBytes;
    const time = data.getFloat32(row, true);
    if (!Number.isFinite(time) || time < 0 || time < previousTime) {
      throw new Error("복습할 관절 기록의 시간이 잘못되었어요.");
    }
    previousTime = time;
    return { time, get points() { return readPoints(row); } };
  });
}
