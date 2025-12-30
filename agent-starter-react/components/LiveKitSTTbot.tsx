import { useEffect, useRef, useState } from "react";

export default function LiveKitSTTBot() {
  const wsRef = useRef<WebSocket | null>(null);
  const [playing, setPlaying] = useState<HTMLAudioElement | null>(null);

  useEffect(() => {
    const ws = new WebSocket("ws://localhost:8000/ws");
    wsRef.current = ws;

    ws.onopen = () => console.log("Connected to backend WebSocket");
    ws.onmessage = (event) => {
      // Receive TTS audio from backend
      const audioBlob = new Blob([event.data], { type: "audio/wav" });
      const audioUrl = URL.createObjectURL(audioBlob);
      const audio = new Audio(audioUrl);
      audio.play();
      setPlaying(audio);
    };

    return () => {
      ws.close();
    };
  }, []);

  const startRecording = async () => {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mediaRecorder = new MediaRecorder(stream);

    mediaRecorder.ondataavailable = (e) => {
      if (wsRef.current?.readyState === WebSocket.OPEN) {
        wsRef.current.send(e.data);
      }
    };

    mediaRecorder.start(250); // send every 250ms
  };

  return (
    <div>
      <h2>LiveKit STT → GPT → TTS Bot</h2>
      <button onClick={startRecording}>Start Talking</button>
    </div>
  );
}
