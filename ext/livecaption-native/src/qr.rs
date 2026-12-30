use crate::types::QrMatrixPayload;
use anyhow::{Context, Result};
use qrcode::{Color, EcLevel, QrCode};

/// 將 URL 編成 QR Code 布林矩陣（供 Native Shell `<Canvas>` 繪製銳利原生圖形）
pub fn encode_qr_matrix(text: &str) -> Result<QrMatrixPayload> {
    let code = QrCode::with_error_correction_level(text.as_bytes(), EcLevel::M)
        .context("failed to encode QR code")?;
    let size = code.width();
    let mut modules = Vec::with_capacity(size * size);
    for y in 0..size {
        for x in 0..size {
            let dark = matches!(code[(x, y)], Color::Dark);
            modules.push(if dark { 1 } else { 0 });
        }
    }
    Ok(QrMatrixPayload {
        text: text.to_string(),
        size,
        modules,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_local_url_into_square_matrix() {
        let qr = encode_qr_matrix("http://192.168.1.50:8765").unwrap();
        assert!(qr.size >= 21);
        assert_eq!(qr.modules.len(), qr.size * qr.size);
        assert!(qr.modules.iter().any(|&v| v == 1));
    }
}
