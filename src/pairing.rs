//! Pairing a phone with this machine (2026-12-04).
//!
//! kotonia-desktop shows the returned URL as a QR code. A logged-in phone
//! that opens it becomes an *operator* of this device: from then on the
//! backend only relays tasks, approvals and the event stream for this
//! device to paired operators, not to any session of the owner
//! (`hage/backend/src/handlers/agent_pairing.rs`). Making the first offer is
//! what switches the device into that mode; a plain `kotonia-cli daemon`
//! that never makes one keeps the old behaviour.

use std::time::Duration;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct PairingOffer {
    /// `https://kotonia.ai/agent/remote/#d=<device>&t=<token>`. The token is
    /// single-use and expires after `expires_in` seconds.
    pub url: String,
    pub expires_in: i64,
}

#[derive(Serialize)]
struct OfferRequest<'a> {
    device_id: &'a str,
}

/// POST /api/agent-runtime/pairing-offers with the device token.
pub async fn create_offer(
    server: &str,
    device_id: &str,
    device_token: &str,
) -> Result<PairingOffer, String> {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Ok(value) = reqwest::header::HeaderValue::from_str(crate::client_info::header_value()) {
        headers.insert(crate::client_info::HEADER, value);
    }
    let http = reqwest::Client::builder()
        .default_headers(headers)
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| format!("http client: {e}"))?;
    let resp = http
        .post(format!(
            "{}/api/agent-runtime/pairing-offers",
            server.trim_end_matches('/')
        ))
        .bearer_auth(device_token)
        .json(&OfferRequest { device_id })
        .send()
        .await
        .map_err(|e| format!("POST pairing-offers: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("pairing-offers returned {status}: {body}"));
    }
    resp.json()
        .await
        .map_err(|e| format!("parse pairing offer: {e}"))
}
