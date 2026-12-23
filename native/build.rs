fn main() {
    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.set("ProductName", "Voice Isolator");
        res.set("FileDescription", "Realtime 48kHz Voice Isolator for Windows");
        res.compile().expect("Failed to embed Windows icon resource");
    }
}
