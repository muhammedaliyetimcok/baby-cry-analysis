from pathlib import Path

from app import ses_analiz_et


def main():
    path = Path(input("Ses dosyasının yolu: ").strip().strip('"').strip("'"))
    if not path.is_file():
        print("Dosya bulunamadı.")
        return
    result = ses_analiz_et(path)
    print(f"Ağlama olasılığı: %{result['crying_probability'] * 100:.2f}")
    print(f"Tahmini neden: {result['top_reason'] or 'Belirlenemedi'}")
    for item in result["probabilities"]:
        print(f"{item['label']}: %{item['probability'] * 100:.2f}")


if __name__ == "__main__":
    main()
