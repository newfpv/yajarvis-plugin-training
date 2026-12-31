use crate::{Result, profile::Profile, training_records::Records};
use base64::{Engine, engine::general_purpose::STANDARD as B64};
use serde_json::{Value, json};
use std::{
    fs,
    io::Read,
    path::PathBuf,
    sync::{Arc, Mutex},
};

const RATE: usize = 16_000;

#[derive(Default)]
struct Ring {
    profile: Profile,
    samples: Vec<i16>,
}

pub struct Training {
    core: PathBuf,
    records: Arc<Records>,
    ring: Mutex<Ring>,
}

impl Training {
    pub fn new(init: &Value) -> std::result::Result<Self, String> {
        let core = init["core_data"]
            .as_str()
            .map(PathBuf::from)
            .ok_or("Нет каталога моделей")?;
        let data = std::env::current_dir().map_err(|error| error.to_string())?;
        let records = Records::new(data);
        records.kick_startup_offload();
        Ok(Self {
            core,
            records,
            ring: Mutex::default(),
        })
    }

    pub async fn request(&self, method: &str, params: Value) -> Result {
        let field = |name| {
            params[name]
                .as_str()
                .ok_or_else(|| format!("Нет поля {name}"))
        };
        let spool = || field("file").map(PathBuf::from);
        // Old plugins reject the new method instead of silently filing
        // another detector's audio under the built-in wake word.
        let (method, profile) = if method == "training.profile" {
            let profile = Profile::parse(field("profile_id")?)?;
            if profile.id().is_empty() {
                return Err("Не выбрана модель фразы".into());
            }
            (field("operation")?, profile)
        } else {
            (method, Profile::default())
        };
        if matches!(method, "training.move" | "training.clip") && !profile.owns(field("name")?) {
            return Err("Запись относится к другой фразе".into());
        }
        match method {
            "training.observe" => {
                let bytes = B64
                    .decode(params["pcm"].as_str().unwrap_or_default())
                    .map_err(|error| error.to_string())?;
                let pcm: Vec<i16> = bytes
                    .chunks_exact(2)
                    .map(|bytes| i16::from_le_bytes([bytes[0], bytes[1]]))
                    .collect();
                let rt = tokio::runtime::Handle::current();
                let collect = params["collect"] == true;
                let hit = params["hit"].as_bool().unwrap_or(false);
                let discard = params["discard"].as_bool().unwrap_or(true);
                self.records.background.frame(&rt, &pcm, discard || hit);
                let mut buffer = self.ring.lock().unwrap();
                if buffer.profile != profile {
                    buffer.samples.clear();
                    buffer.profile = profile.clone();
                }
                let ring = &mut buffer.samples;
                if !collect {
                    if !ring.is_empty() {
                        ring.clear();
                        ring.shrink_to_fit();
                    }
                    return Ok(Value::Null);
                }
                if ring.len() + pcm.len() > RATE * 6 {
                    let skip = ring.len().saturating_sub(RATE * 3);
                    ring.drain(..skip);
                }
                ring.extend_from_slice(&pcm);
                if !discard {
                    let prob = params["prob"].as_f64().unwrap_or(0.) as f32;
                    let trigger_tail = params["trigger_tail"].as_u64().unwrap_or(0) as usize;
                    let loud = pcm.iter().any(|sample| !(-600..=600).contains(sample));
                    if let Some(kind) = self.records.sample_kind(&profile, hit, prob, loud) {
                        let clip = &ring[ring.len().saturating_sub(RATE * 3)..];
                        if clip.len() >= RATE {
                            let limit = params["limit"].as_i64().unwrap_or(1);
                            let wake_id = params["wake_id"]
                                .as_str()
                                .filter(|s| !s.is_empty() && kind == "pos")
                                .map(str::to_owned);
                            let trigger_ms = (kind != "bg").then(|| {
                                (clip.len().saturating_sub(trigger_tail) * 1000 / RATE) as u32
                            });
                            self.records.save_soon(
                                &rt,
                                profile,
                                kind,
                                clip.to_vec(),
                                prob,
                                trigger_ms,
                                limit,
                                wake_id,
                            );
                        }
                    }
                }
                Ok(Value::Null)
            }
            "training.review_wake" => {
                let wake_id = field("wake_id")?;
                let label = field("label")?;
                let pcm = if let Some(b64) = params["pcm"].as_str().filter(|s| !s.is_empty()) {
                    let bytes = B64.decode(b64).map_err(|error| error.to_string())?;
                    bytes
                        .chunks_exact(2)
                        .map(|b| i16::from_le_bytes([b[0], b[1]]))
                        .collect()
                } else {
                    Vec::new()
                };
                let prob = params["prob"].as_f64().unwrap_or(0.95) as f32;
                let limit = params["limit"].as_i64().unwrap_or(1);
                self.records
                    .review_wake(&profile, wake_id, label, &pcm, prob, limit)
                    .await
            }
            "training.mark_wake" => {
                self.records.mark_wake(&profile, field("wake_id")?, field("label")?).await
            }
            "training.summary" => {
                self.records.summary(&profile, params["limit"].as_i64().unwrap_or(1)).await
            }
            "training.background.status" => Ok(self.records.background.status()),
            "training.background.start" => {
                let minutes = params["minutes"]
                    .as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or("Неверная длительность")?;
                self.records.background.start(minutes)?;
                Ok(self.records.background.status())
            }
            "training.background.stop" => {
                self.records.background.stop();
                Ok(self.records.background.status())
            }
            "training.background.connect" => {
                self.records.background.connect().await?;
                Ok(self.records.background.status())
            }
            "training.background.disconnect" => {
                self.records.background.disconnect().await?;
                Ok(self.records.background.status())
            }
            "training.records" => {
                let previous = profile.id().is_empty()
                    && self
                        .core
                        .join("plugins/training/data/wake.bin.tuned.prev")
                        .is_file();
                Ok(self
                    .records
                    .snapshot(
                        &profile,
                        params["mode"] == true,
                        params["voice_review"] == true,
                        params["limit"].as_i64().unwrap_or(1),
                        previous,
                        params["refresh"] == true,
                    )
                    .await)
            }
            "training.clear" => {
                self.records.clear(&profile).await?;
                Ok(Value::Null)
            }
            "training.move" => {
                self.records
                    .move_clip(field("kind")?, field("name")?, field("to")?)
                    .await?;
                Ok(Value::Null)
            }
            "training.clip" => {
                let clip = self.records.read(field("kind")?, field("name")?).await?;
                tokio::fs::write(spool()?, clip)
                    .await
                    .map_err(|error| error.to_string())?;
                Ok(Value::Null)
            }
            "training.archive" => {
                let sensitivity = params["sensitivity"].as_i64().unwrap_or(0);
                #[cfg(unix)]
                if let Some(path) = params["socket"].as_str() {
                    let stream = std::os::unix::net::UnixStream::connect(path)
                        .map_err(|error| error.to_string())?;
                    stream
                        .set_write_timeout(Some(std::time::Duration::from_secs(35)))
                        .map_err(|error| error.to_string())?;
                    self.records
                        .archive(&self.core, &profile, sensitivity, stream)
                        .await?;
                    return Ok(Value::Null);
                }
                let file = fs::OpenOptions::new()
                    .write(true)
                    .truncate(true)
                    .open(spool()?)
                    .map_err(|error| error.to_string())?;
                self.records
                    .archive(&self.core, &profile, sensitivity, file)
                    .await?;
                Ok(Value::Null)
            }
            "training.compact" => {
                let records = self.records.clone();
                tokio::task::spawn_blocking(move || records.compact())
                    .await
                    .map_err(|error| error.to_string())?
            }
            "training.refine" if !profile.id().is_empty() => {
                let clips = self.records.examples(&profile).await?;
                let root = self.records.data_dir().to_owned();
                let core = self.core.clone();
                let sensitivity = params["sensitivity"].as_u64().unwrap_or(5) as usize;
                tokio::task::spawn_blocking(move || {
                    let (_, model) = profile.named_model(&root)?;
                    let features = fs::read(core.join("oww.bin"))
                        .map_err(|_| "На колонке нет слоя признаков openWakeWord")?;
                    let updated =
                        jarvis_wake_train::refine(&features, &model, &clips, sensitivity)?;
                    Ok(json!(B64.encode(updated)))
                })
                .await
                .map_err(|e| e.to_string())?
            }
            "training.train" => {
                let core = self.core.clone();
                let path = spool()?;
                tokio::task::spawn_blocking(move || {
                    let features = fs::File::open(core.join("oww.bin"))
                        .map_err(|_| "На колонке нет слоя признаков openWakeWord")?;
                    let mut bytes = Vec::new();
                    features
                        .take(4 << 20)
                        .read_to_end(&mut bytes)
                        .map_err(|error| error.to_string())?;
                    let input = fs::read(path).map_err(|error| error.to_string())?;
                    let model = jarvis_wake_train::train(&bytes, &input)?;
                    Ok(json!(B64.encode(model)))
                })
                .await
                .map_err(|error| error.to_string())?
            }
            _ => Err(format!("Плагин не поддерживает метод {method}")),
        }
    }

    pub fn stop(&self) {
        self.records.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn switch_profiles_drops_history_and_preserves_old_reviews() {
        let core = std::env::temp_dir().join(format!("training-{}", crate::storage::rand_hex(6)));
        let root = core.join("plugins/training/data");
        fs::create_dir_all(root.join("wake-profiles")).unwrap();
        let training = Training {
            core: core.clone(),
            records: Records::new(root.clone()),
            ring: Mutex::default(),
        };
        let id = "ab".repeat(16);
        let named = |method: &str, mut params: Value| {
            params["operation"] = json!(method);
            params["profile_id"] = json!(id);
            training.request("training.profile", params)
        };
        assert!(named("training.archive", json!({})).await.is_err());
        assert!(Profile::parse("../wake.bin").is_err());
        let pcm = B64.encode(vec![0; RATE * 2]);
        let review = json!({"wake_id": "w1", "label": "pos", "pcm": pcm, "limit": 10});
        let old = training
            .request("training.review_wake", review.clone())
            .await
            .unwrap();
        let hit = json!({"collect":true, "hit":true, "discard":false, "pcm":pcm, "wake_id":"w1"});
        training
            .request("training.observe", json!({"collect":true, "pcm":pcm}))
            .await
            .unwrap();
        named(
            "training.observe",
            json!({"collect":true,"pcm":B64.encode([0; 320])}),
        )
        .await
        .unwrap();
        assert_eq!(training.ring.lock().unwrap().samples.len(), 160);
        named("training.observe", hit).await.unwrap();
        for _ in 0..50 {
            if named("training.records", json!({})).await.unwrap()["counts"]["pos"] == 1 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        let clip = named("training.review_wake", review).await.unwrap();
        assert_eq!(clip["status"], "updated");
        assert_ne!(clip["name"], old["name"]);
        assert!(
            named(
                "training.move",
                json!({"name":old["name"], "kind":"pos", "to":"false"})
            )
            .await
            .is_err()
        );
        named(
            "training.move",
            json!({"name":clip["name"], "kind":"pos", "to":"false"}),
        )
        .await
        .unwrap();
        let records = named("training.records", json!({})).await.unwrap();
        assert_eq!(records["counts"]["false"], 1);
        assert_eq!(records["counts"]["pos"], 0);
        assert_eq!(records["prev_model"], false);
        let selected = Profile::parse(&id).unwrap();
        let examples = training.records.examples(&selected).await.unwrap();
        assert_eq!(examples.len(), 1);
        assert!(!examples[0].positive);
        fs::write(core.join("wake.bin"), b"builtin").unwrap();
        fs::write(root.join("wake.bin.tuned"), b"tuned").unwrap();
        assert!(selected.model(&root, &core).is_err());
        let path = root.join("wake-profiles").join(format!("{id}.bin"));
        fs::write(&path, b"JWP1").unwrap();
        assert!(selected.model(&root, &core).is_err());
        let mut data = b"JWP1".to_vec();
        data.extend_from_slice(&("Орион".len() as u16).to_le_bytes());
        data.extend_from_slice("Орион".as_bytes());
        data.extend_from_slice(b"OWWHmodel");
        fs::write(path, data).unwrap();
        fs::write(core.join("oww.bin"), b"features").unwrap();
        let file = core.join("export.zip");
        fs::File::create(&file).unwrap();
        named("training.archive", json!({"file":file, "sensitivity":7}))
            .await
            .unwrap();
        let mut zip = zip::ZipArchive::new(fs::File::open(&file).unwrap()).unwrap();
        let mut model = Vec::new();
        zip.by_name("wake.bin")
            .unwrap()
            .read_to_end(&mut model)
            .unwrap();
        assert_eq!(model, b"OWWHmodel");
        let meta: Value = serde_json::from_reader(zip.by_name("wake.json").unwrap()).unwrap();
        assert_eq!(
            meta,
            json!({"profile_id":id,"phrase":"Орион","sensitivity":7})
        );
        assert!(zip.by_name("oww.bin").is_ok());
        assert!(zip.by_name("finetune_oww.py").is_ok());
        assert_eq!(zip.file_names().filter(|n| n.ends_with(".wav")).count(), 1);
        assert!(zip.file_names().any(|n| n.starts_with("false/wp")));
        drop(zip);
        named("training.clear", json!({})).await.unwrap();
        assert_eq!(
            named("training.records", json!({})).await.unwrap()["local"],
            0
        );
        assert_eq!(
            training
                .request("training.records", json!({}))
                .await
                .unwrap()["counts"]["pos"],
            1
        );
        training.stop();
        fs::remove_dir_all(core).unwrap();
    }
}
