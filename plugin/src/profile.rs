//! A named wake model is identified by the core's 32-hex ID, never by user input
//! such as a phrase or a path. Untagged clips belong to the built-in detector.
use std::{fs, io::Read, path::Path};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Profile(String);

impl Profile {
    pub fn parse(id: &str) -> Result<Self, String> {
        if !id.is_empty() && !(id.len() == 32 && id.bytes().all(|c| c.is_ascii_hexdigit())) {
            return Err("Неверный ID фразы".into());
        }
        Ok(Self(id.to_owned()))
    }

    pub fn id(&self) -> &str {
        &self.0
    }

    pub fn prefix(&self) -> String {
        if self.0.is_empty() {
            String::new()
        } else {
            format!("wp{}_", self.0)
        }
    }

    // Keep the tag on moves, review, cloud sync and export. The on-device
    // storage budget and the Yandex Disk account remain shared.
    pub fn owns(&self, name: &str) -> bool {
        let tag = name
            .strip_prefix("wp")
            .and_then(|s| s.split_once('_'))
            .map(|(id, _)| id)
            .filter(|id| id.len() == 32 && id.bytes().all(|c| c.is_ascii_hexdigit()));
        tag.unwrap_or_default() == self.0
    }

    pub fn model(&self, root: &Path, core: &Path) -> Result<(String, Vec<u8>), String> {
        if self.0.is_empty() {
            let model = fs::read(root.join("wake.bin.tuned"))
                .or_else(|_| fs::read(core.join("wake.bin")))
                .map_err(|e| e.to_string())?;
            return Ok(("Джарвис".into(), model));
        }
        self.named_model(root)
    }

    pub fn named_model(&self, root: &Path) -> Result<(String, Vec<u8>), String> {
        // JWP1 | phrase byte length (u16 LE) | UTF-8 phrase | raw detector.
        const MAX: usize = 4 << 20;
        let mut file = fs::File::open(root.join("wake-profiles").join(format!("{}.bin", self.0)))
            .map_err(|_| "Модель выбранной фразы не найдена")?;
        let invalid = "Повреждён профиль активации";
        let mut header = [0; 6];
        file.read_exact(&mut header).map_err(|_| invalid)?;
        let length = u16::from_le_bytes([header[4], header[5]]) as usize;
        if &header[..4] != b"JWP1" || !(1..=192).contains(&length) {
            return Err(invalid.into());
        }
        let mut phrase = vec![0; length];
        file.read_exact(&mut phrase).map_err(|_| invalid)?;
        let phrase = String::from_utf8(phrase).map_err(|_| invalid)?;
        let mut model = Vec::new();
        file.take(MAX as u64 + 1)
            .read_to_end(&mut model)
            .map_err(|_| invalid)?;
        if model.len() > MAX
            || ![&b"OWWH"[..], b"OWH2", b"JKWS1"]
                .iter()
                .any(|m| model.starts_with(m))
        {
            return Err(invalid.into());
        }
        Ok((phrase, model))
    }
}
