//! Adapt a locally enrolled OWWH classifier without changing its feature
//! extractor, architecture or sensitivity scale.
use super::{EMB, HOP, Oww, RATE, Windows, dot, head, sigmoid};

pub struct Example {
    pub pcm: Vec<i16>,
    pub positive: bool,
    pub trigger_ms: Option<u32>,
}

fn unpack(bytes: &[u8]) -> Option<(usize, Vec<f32>, f32, [f32; 10])> {
    let seq = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    if !(1..=40).contains(&seq) || bytes.len() != 100 + 8 * seq * EMB {
        return None;
    }
    let values: Vec<_> = bytes[16..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let thresholds = values[..10].try_into().ok()?;
    let weights = values[10..10 + seq * EMB].to_vec();
    let bias = values[10 + 2 * seq * EMB];
    // Both ReLUs, including their signs, must encode the linear head from train().
    if !values.iter().all(|v| v.is_finite()) || head(seq, &weights, bias, thresholds) != bytes {
        return None;
    }
    Some((seq, weights, bias, thresholds))
}

pub fn can_refine(model: &[u8]) -> bool {
    unpack(model).is_some()
}

pub fn refine(
    features: &[u8],
    model: &[u8],
    clips: &[Example],
    sensitivity: usize,
) -> Result<Vec<u8>, String> {
    let (seq, mut weights, mut bias, thresholds) =
        unpack(model).ok_or("На колонке можно дообучить только модель, созданную с микрофона")?;
    let mut extractor = Oww::load(features, model, Box::new(|| 5))?;
    let mut positive = Vec::new();
    let mut negative = Vec::new();
    // Keep only the strongest matching window per clip, not minutes of features.
    // The trigger is close to the end of the phrase. A reviewed near miss may
    // peak slightly later than the recorded position.
    for clip in clips {
        let windows = Windows::of(&mut extractor, &clip.pcm, seq, 1.0);
        let trigger = clip.trigger_ms.map(|ms| ms as u64 * RATE as u64 / 1000);
        let peak = windows
            .values
            .into_iter()
            .filter(|(t, _)| {
                *t <= clip.pcm.len() + HOP
                    && trigger.is_none_or(|at| (*t as u64).abs_diff(at) <= 5 * HOP as u64)
            })
            .map(|(_, row)| row)
            .max_by(|a, b| dot(a, &weights).total_cmp(&dot(b, &weights)));
        if let Some(row) = peak {
            if clip.positive {
                positive.push(row);
            } else {
                negative.push(row);
            }
        }
    }
    if positive.len() < 5 || negative.len() < 3 {
        return Err(
            "Нужно 5 подтверждённых обращений и 3 ложных срабатывания или записи фона".into(),
        );
    }
    let p = thresholds[sensitivity.clamp(1, 10) - 1].clamp(0.0001, 0.9999);
    let boundary = (p / (1.0 - p)).ln();
    adapt(&mut weights, &mut bias, boundary, &positive, &negative)?;
    Ok(head(seq, &weights, bias, thresholds))
}

// Fit a small regularized correction to the original logits. Center features
// so the large common background component does not dominate the step size.
fn adapt(
    weights: &mut [f32],
    bias: &mut f32,
    boundary: f32,
    pos: &[Vec<f32>],
    neg: &[Vec<f32>],
) -> Result<(), String> {
    let mut mean = vec![0.0; weights.len()];
    for group in [pos, neg] {
        for row in group {
            for (m, x) in mean.iter_mut().zip(row) {
                *m += x * 0.5 / group.len() as f32;
            }
        }
    }
    let mut rows = Vec::new();
    let mut norm = 1.0;
    for (group, y) in [(pos, 1.0), (neg, 0.0)] {
        for row in group {
            let x: Vec<_> = row.iter().zip(&mean).map(|(x, m)| x - m).collect();
            let scale = 0.5 / group.len() as f32;
            norm += scale * dot(&x, &x);
            rows.push((x, dot(weights, row) + *bias - boundary, y, scale));
        }
    }
    let mut delta = vec![0.0; weights.len()];
    let mut grad = delta.clone();
    let mut offset = 0.0;
    for _ in 0..48 {
        grad.fill(0.0);
        let mut shift = 0.0;
        for (x, initial, y, scale) in &rows {
            let error = (sigmoid(initial + dot(&delta, x) + offset) - y) * scale;
            shift += error;
            for (g, x) in grad.iter_mut().zip(x) {
                *g += error * x;
            }
        }
        for (d, g) in delta.iter_mut().zip(&grad) {
            *d -= g / norm + 0.02 * *d;
        }
        offset -= 0.25 * (shift + 0.1 * offset);
    }
    let loss = |updated: bool| {
        rows.iter()
            .map(|(x, initial, y, scale)| {
                let logit = initial
                    + if updated {
                        dot(&delta, x) + offset
                    } else {
                        0.0
                    };
                let margin = logit * (2.0 * y - 1.0);
                scale * (-margin).clamp(-50.0, 50.0).exp().ln_1p()
            })
            .sum::<f32>()
    };
    let improvement = loss(false) - loss(true);
    if !improvement.is_finite() || improvement <= 1e-6 {
        return Err("Не удалось улучшить модель на этих записях. Добавьте ещё примеры".into());
    }
    *bias += offset - dot(&delta, &mean);
    for (w, d) in weights.iter_mut().zip(delta) {
        *w += d;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn improves_both_labels_and_preserves_enrollment_format() {
        let mut w = vec![0.0; EMB];
        let mut b = 0.0;
        let mut yes = vec![1.0; EMB];
        yes[0] = 3.0;
        let no = vec![1.0; EMB];
        adapt(&mut w, &mut b, 0.0, &[yes.clone()], &[no.clone()]).unwrap();
        assert!(dot(&w, &yes) + b > 0.0 && dot(&w, &no) + b < 0.0);
        let mut bytes = head(1, &w, b, [0.5; 10]);
        assert!(can_refine(&bytes));
        bytes.pop();
        assert!(!can_refine(&bytes));
        assert!(!can_refine(b"JKWS1"));
    }
}
