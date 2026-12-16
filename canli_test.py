from app import analyze_waveform, modeli_yukle

SURE = 5
SAMPLING_RATE = 16000


def main():
    import sounddevice as sd

    modeli_yukle()
    print("Canlı analiz başladı. Çıkmak için Ctrl+C.")
    try:
        while True:
            audio = sd.rec(SURE * SAMPLING_RATE, samplerate=SAMPLING_RATE, channels=1, dtype="float32")
            sd.wait()
            result = analyze_waveform(audio.ravel())
            print(f"Ağlama olasılığı: %{result['crying_probability'] * 100:.2f}")
            if result["is_crying"]:
                print(f"Tahmini neden: {result['top_reason'] or 'Belirlenemedi'}")
            else:
                print("Ağlama algılanmadı.")
    except KeyboardInterrupt:
        sd.stop()
        print("Canlı analiz sonlandırıldı.")


if __name__ == "__main__":
    main()
