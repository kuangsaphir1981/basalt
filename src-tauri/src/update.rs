//! Desktop update checker.
//!
//! Calls the GitHub Releases API unauthenticated and compares the latest
//! `v<version>-desktop` tag to the locally running version. Runs entirely in
//! the background from the UI; failures are reported in the result instead of
//! panicking the whole app.

use serde::Serialize;
use std::time::Duration;

const API_BASE: &str = "https://api.github.com/repos/kuangsaphir1981/basalt/releases";

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateInfo {
    /// Locally installed version, e.g. "0.1.2".
    pub current_version: String,
    /// Latest published release on GitHub, e.g. "0.1.2". `None` when the check
    /// failed or no matching release exists.
    pub latest_version: Option<String>,
    /// True when a newer release exists.
    pub has_update: bool,
    /// The release's HTML page URL, or `None` if it was not found.
    pub release_url: Option<String>,
    /// Short human-readable status message (Chinese, matches UI tone).
    pub status: String,
}

fn normalize(tag: &str) -> Option<String> {
    let t = tag.trim();
    if let Some(rest) = t.strip_prefix('v') {
        let version = rest.strip_suffix("-desktop").unwrap_or(rest);
        if !version.is_empty() && version.chars().any(|c| c.is_ascii_digit()) {
            return Some(version.to_string());
        }
    }
    None
}

fn semver_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    fn parse(s: &str) -> Vec<u32> {
        s.split('.')
            .map(|p| {
                p.split(|c: char| !c.is_ascii_digit())
                    .next()
                    .unwrap_or("")
                    .parse::<u32>()
                    .unwrap_or(0)
            })
            .collect()
    }
    let pa = parse(a);
    let pb = parse(b);
    let len = pa.len().max(pb.len());
    for i in 0..len {
        let x = pa.get(i).copied().unwrap_or(0);
        let y = pb.get(i).copied().unwrap_or(0);
        match x.cmp(&y) {
            std::cmp::Ordering::Equal => continue,
            ord => return ord,
        }
    }
    std::cmp::Ordering::Equal
}

/// Locally installed version, baked in at build time. Tauri injects the
/// package version into the context; we read it through the manager below.
#[tauri::command]
pub fn get_app_version(app: tauri::AppHandle) -> String {
    app.package_info().version.to_string()
}

/// Check GitHub for a newer desktop release.
#[tauri::command]
pub async fn check_update(
    app: tauri::AppHandle,
    current_version: Option<String>,
) -> Result<UpdateInfo, String> {
    let current = current_version.unwrap_or_else(|| app.package_info().version.to_string());

    let client = reqwest::Client::builder()
        .user_agent("basalt-desktop-update-check")
        .timeout(Duration::from_secs(10))
        .build()
        .map_err(|e| e.to_string())?;

    let resp = client
        .get(format!("{}?per_page=5&sort=created&direction=desc", API_BASE))
        .send()
        .await
        .map_err(|e| format!("网络错误: {}", e))?;

    if !resp.status().is_success() {
        return Ok(UpdateInfo {
            current_version: current,
            latest_version: None,
            has_update: false,
            release_url: None,
            status: format!("检查失败（HTTP {}），请稍后再试", resp.status()),
        });
    }

    let releases: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    let mut latest: Option<(String, String)> = None; // (version, url)

    if let Some(arr) = releases.as_array() {
        for rel in arr {
            let Some(tag) = rel["tag_name"].as_str() else { continue };
            let Some(version) = normalize(tag) else { continue };
            if rel["draft"].as_bool().unwrap_or(false) {
                continue;
            }
            let url = rel["html_url"].as_str().map(String::from);
            latest = Some((version, url.unwrap_or_default()));
            break;
        }
    }

    let Some((latest_version, release_url)) = latest else {
        return Ok(UpdateInfo {
            current_version: current,
            latest_version: None,
            has_update: false,
            release_url: None,
            status: "未在 GitHub 上找到任何发布版本".to_string(),
        });
    };

    let order = semver_cmp(&latest_version, &current);
    let has_update = order == std::cmp::Ordering::Greater;

    let status = if has_update {
        format!("发现新版本 v{}（当前 v{}）", latest_version, current)
    } else if order == std::cmp::Ordering::Equal {
        "已是最新版本".to_string()
    } else {
        "当前版本已是最新".to_string()
    };

    Ok(UpdateInfo {
        current_version: current,
        latest_version: Some(latest_version),
        has_update,
        release_url: if release_url.is_empty() { None } else { Some(release_url) },
        status,
    })
}

