use std::error::Error;

use crate::constants::{ERROR_LM_STUDIO_UNAVAILABLE, ERROR_TIMEOUT};
use crate::error::ProxyError;

/// Render an error followed by every cause beneath it, outermost first.
///
/// reqwest's `Display` names the failure and its url but not the serde or
/// hyper error it wraps, which is the part that says what broke.
pub fn error_chain(err: &dyn Error) -> String {
    let mut message = err.to_string();
    let mut cause = err.source();
    while let Some(current) = cause {
        message.push_str(": ");
        message.push_str(&current.to_string());
        cause = current.source();
    }
    message
}

pub fn map_reqwest_error(err: reqwest::Error) -> ProxyError {
    if err.is_connect() {
        ProxyError::lm_studio_unavailable(ERROR_LM_STUDIO_UNAVAILABLE)
    } else if err.is_timeout() {
        ProxyError::lm_studio_unavailable(ERROR_TIMEOUT)
    } else {
        log::error!("HTTP request failed: {}", err);
        ProxyError::internal_server_error(&format!("LM Studio request failed: {}", err))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/http_error.rs"]
mod tests;
