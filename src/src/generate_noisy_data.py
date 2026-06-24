# Filename: generate_noisy_datasets.py
import subprocess
import os

def create_degraded_video(input_video, output_video, snr_db, noise_visual_intensity):
    """
    Usa o FFmpeg para aplicar ruído visual (grão) e ruído acústico (White Noise)
    com base num nível de SNR pretendido.
    """
    print(f"A gerar: {output_video} (Áudio SNR: {snr_db}dB, Ruído Vídeo: {noise_visual_intensity})")
    
    # Filtro de Áudio: adiciona ruído gaussiano (volume adaptado para simular o SNR)
    # Filtro de Vídeo: 'noise' adiciona ruído aleatório nos pixéis (luma e chroma)
    audio_filter = f"anoise=c=white:v={0.01 if snr_db==30 else 0.05 if snr_db==20 else 0.15}"
    video_filter = f"noise=alls={noise_visual_intensity}:allf=t"
    
    cmd = [
        "ffmpeg", "-y", 
        "-i", input_video,
        "-vf", video_filter,
        "-af", audio_filter,
        "-c:v", "libx264", "-crf", "18", # Mantém a compressão estável
        "-c:a", "aac",
        output_video
    ]
    
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def main():
    input_base = "data/samples/patient_clean.mp4"
    os.makedirs("data/noise_tests", exist_ok=True)
    
    if not os.path.exists(input_base):
        print(f"Coloca primeiro um vídeo limpo em: {input_base}")
        return

    # Cenário 1: Ambiente Clínico Excelente (30dB de áudio, quase sem ruído de imagem)
    create_degraded_video(input_base, "data/noise_tests/env_30db_clean.mp4", snr_db=30, noise_visual_intensity=2)
    
    # Cenário 2: Ruído Residencial Médio (20dB de áudio, algum grão na imagem)
    create_degraded_video(input_base, "data/noise_tests/env_20db_medium.mp4", snr_db=20, noise_visual_intensity=10)
    
    # Cenário 3: Ruído Crítico/Rua (10dB de áudio, imagem muito ruidosa)
    create_degraded_video(input_base, "data/noise_tests/env_10db_severe.mp4", snr_db=10, noise_visual_intensity=25)
    
    print("Todos os datasets ruidosos foram criados com sucesso!")

if __name__ == "__main__":
    main()