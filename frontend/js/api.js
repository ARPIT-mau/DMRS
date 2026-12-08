/** Thin fetch wrapper for the FairFlix REST API (consistent {success, data, meta, error} envelope). */
export class ApiError extends Error {
  constructor(message, status = 0, code = "error") {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export async function api(path, { method = "GET", body, params } = {}) {
  const url = new URL(`/api${path}`, window.location.origin);
  for (const [key, value] of Object.entries(params || {})) {
    if (value !== undefined && value !== null && value !== "") url.searchParams.set(key, value);
  }
  const headers = { "X-Requested-With": "FairFlix" };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let response;
  try {
    response = await fetch(url, {
      method,
      headers,
      credentials: "same-origin",
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError("Could not reach the server. Check your connection and try again.", 0, "network");
  }
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new ApiError("The server sent an unexpected response.", response.status, "bad_response");
  }
  if (!payload.success) {
    throw new ApiError(payload.error?.message || "Request failed.", response.status, payload.error?.code);
  }
  return payload;
}

let cachedUser;
export async function currentUser(force = false) {
  if (cachedUser !== undefined && !force) return cachedUser;
  try {
    cachedUser = (await api("/auth/me")).data;
  } catch (error) {
    if (error.status !== 401) throw error;
    cachedUser = null;
  }
  return cachedUser;
}

let cachedMeta;
export async function catalogueMeta() {
  if (!cachedMeta) cachedMeta = (await api("/movies/meta")).data;
  return cachedMeta;
}
