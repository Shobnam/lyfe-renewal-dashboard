import base64
import hashlib
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
import streamlit as st

st.set_page_config(page_title="GitHub Sync Test", page_icon="🧪", layout="wide")
st.title("🧪 GitHub Persistent Sync Test")


def now_ist():
    try:
        return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M:%S IST")
    except Exception:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_cfg(key, default=""):
    try:
        if hasattr(st, "secrets") and key in st.secrets and str(st.secrets[key]).strip():
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return str(os.getenv(key, default) or "").strip()


TOKEN = get_cfg("GITHUB_TOKEN")
REPO = get_cfg("GITHUB_REPO", "Shobnam/lyfe-renewal-data")
BRANCH = get_cfg("GITHUB_BRANCH", "main")
FILE_PATH = get_cfg("GITHUB_FILE_PATH", "latest_patients_data.xlsx").lstrip("/")
META_PATH = get_cfg("GITHUB_META_PATH", "latest_patients_data_meta.json").lstrip("/")

st.caption(f"Repo: `{REPO}` | Branch: `{BRANCH}` | File: `{FILE_PATH}` | Token set: `{bool(TOKEN)}`")


def gh_headers():
    return {
        "Authorization": f"Bearer {TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def gh_get(path):
    r = requests.get(
        f"https://api.github.com/repos/{REPO}/contents/{path}",
        headers=gh_headers(),
        params={"ref": BRANCH},
        timeout=30,
    )
    if r.status_code == 404:
        return None, None
    r.raise_for_status()
    data = r.json()
    sha = data.get("sha")
    b64 = (data.get("content") or "").replace("\n", "").strip()
    if b64:
        return base64.b64decode(b64), sha
    if sha:
        br = requests.get(
            f"https://api.github.com/repos/{REPO}/git/blobs/{sha}",
            headers=gh_headers(),
            timeout=45,
        )
        br.raise_for_status()
        bdata = br.json()
        bb64 = (bdata.get("content") or "").replace("\n", "").strip()
        if bb64 and bdata.get("encoding") == "base64":
            return base64.b64decode(bb64), sha
    if data.get("download_url"):
        dr = requests.get(data["download_url"], headers=gh_headers(), timeout=45)
        dr.raise_for_status()
        return dr.content, sha
    return None, sha


def gh_put(path, raw_bytes, msg):
    _, sha = gh_get(path)
    payload = {
        "message": msg,
        "content": base64.b64encode(raw_bytes).decode("ascii"),
        "branch": BRANCH,
    }
    if sha:
        payload["sha"] = sha
    r = requests.put(
        f"https://api.github.com/repos/{REPO}/contents/{path}",
        headers=gh_headers(),
        json=payload,
        timeout=45,
    )
    r.raise_for_status()


if "test_bytes" not in st.session_state:
    st.session_state.test_bytes = None
if "test_meta" not in st.session_state:
    st.session_state.test_meta = None
if "loaded_once" not in st.session_state:
    st.session_state.loaded_once = False

col_r1, col_r2 = st.columns([1, 5])
if col_r1.button("🔄 Reload from GitHub"):
    st.session_state.loaded_once = False

if not st.session_state.loaded_once:
    try:
        raw_gh, sha_gh = gh_get(FILE_PATH)
        meta_gh, _ = gh_get(META_PATH)
        meta_obj = json.loads(meta_gh.decode("utf-8")) if meta_gh else {}
        if raw_gh:
            st.session_state.test_bytes = raw_gh
            st.session_state.test_meta = {
                "filename": meta_obj.get("original_name", FILE_PATH),
                "updated_at": meta_obj.get("updated_at", "From GitHub"),
                "size_kb": round(len(raw_gh) / 1024, 1),
                "sha": (sha_gh or "")[:8],
            }
        else:
            st.warning(f"GitHub par `{FILE_PATH}` nahi mili (404 / empty).")
    except Exception as e:
        st.error(f"GET Error: {e}")
    st.session_state.loaded_once = True

up = st.file_uploader("Upload Excel (.xlsx) to test GitHub save + refresh", type=["xlsx"])
if up is not None:
    sig = f"{up.name}|{up.size}"
    if st.session_state.get("last_sig") != sig:
        try:
            raw = up.getvalue()
            ts = now_ist()
            meta_obj = {
                "original_name": up.name,
                "updated_at": ts,
                "size_kb": round(len(raw) / 1024, 1),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            gh_put(FILE_PATH, raw, f"Test upload {up.name} ({ts})")
            gh_put(META_PATH, json.dumps(meta_obj, indent=2).encode("utf-8"), f"Test meta {up.name}")
            st.session_state.test_bytes = raw
            st.session_state.test_meta = {
                "filename": up.name,
                "updated_at": ts,
                "size_kb": round(len(raw) / 1024, 1),
            }
            st.session_state.last_sig = sig
            st.success(f"Saved `{up.name}` to GitHub at {ts}")
        except Exception as e:
            st.error(f"PUT Error: {e}")

if st.session_state.test_bytes and st.session_state.test_meta:
    m = st.session_state.test_meta
    st.info(f"**Loaded File:** `{m.get('filename')}` | **Size:** {m.get('size_kb')} KB | **Time:** {m.get('updated_at')}")
    st.download_button("Download Loaded File to Verify", st.session_state.test_bytes, file_name=m.get("filename", "test.xlsx"))
