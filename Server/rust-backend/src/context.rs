use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
pub struct LastPartial(Arc<Mutex<String>>);

impl LastPartial {
    pub fn new() -> Self {
        Self(Arc::new(Mutex::new(String::new())))
    }

    pub fn set(&self, text: impl Into<String>) {
        if let Ok(mut g) = self.0.lock() {
            *g = text.into();
        }
    }

    pub fn take(&self) -> String {
        self.0
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default()
    }

    pub fn clear(&self) {
        if let Ok(mut g) = self.0.lock() {
            g.clear();
        }
    }
}
