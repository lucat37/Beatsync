// A File or a server-side library selection can be shared across comparisons.
const knownTracks = new WeakMap();

export function trackSource(asset) {
  return asset?.file || (asset?.libraryName ? asset : null);
}

async function register(source) {
  let task = knownTracks.get(source);
  if (!task) {
    const body = new FormData();
    if (source.libraryName) body.append('library_name', source.libraryName);
    else body.append('video', source);
    task = fetch('/api/dance/tracks', { method: 'POST', body }).then(async response => {
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || '영상에서 관절을 읽지 못했어요.');
      return data.id;
    });
    knownTracks.set(source, task);
  }
  try {
    return await task;
  } catch (error) {
    if (knownTracks.get(source) === task) knownTracks.delete(source);
    throw error;
  }
}

export async function postWithTracks(url, selectedFiles, fields = new FormData()) {
  const selected = Object.entries(selectedFiles).filter(([, file]) => file);
  for (let attempt = 0; attempt <= selected.length; attempt++) {
    for (const [key, file] of selected) fields.set(key + '_id', await register(file));
    const response = await fetch(url, { method: 'POST', body: fields });
    if (response.status !== 410 || attempt === selected.length) return response;
    const { expired_id } = await response.clone().json();
    for (const [key, file] of selected) {
      if (fields.get(key + '_id') === expired_id) knownTracks.delete(file);
    }
  }
}
