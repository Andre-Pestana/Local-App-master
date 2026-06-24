# Filename: stress_test_platform.py
import time
import subprocess
import os
import sys
import psutil
import pandas as pd
from datetime import datetime

def launch_mock_patient_video(video_path):
    """ Lança o FFplay para reproduzir o vídeo em loop. """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Vídeo de teste não encontrado em: {video_path}")
        
    print("\n[MOCK] A inicializar o vídeo do 'Paciente Simulado' em loop...")
    cmd = [
        "ffplay", 
        "-window_title", "MockPatientVideo", 
        "-loop", "0", 
        "-noborder",
        "-f", "dshow",                                      
        "-audiodev", "CABLE Output (2- VB-Audio Virtual Cable)",  
        video_path
    ]
    player_process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3) 
    return player_process

def run_background_simulation(video_stimulus_path, run_duration_minutes=15):
    print(f"=========================================================")
    print(f"INICIANDO SIMULAÇÃO DE AMBIENTE REMOTO ({run_duration_minutes} Minutos)")
    print(f"=========================================================")
    
    player_proc = None
    platform_proc = None
    telemetry_log = []
    
    try:
        # 1. Lança o vídeo em loop que simula o feed da chamada remota
        player_proc = launch_mock_patient_video(video_stimulus_path)
        
        # --- VERIFICAÇÃO DE SEGURANÇA ---
        print("\n" + "?"*60)
        print("[VERIFICAÇÃO DE LOOP]: A janela 'MockPatientVideo' abriu com sucesso?")
        print("Confirma se o vídeo está a dar e em loop infinito antes de continuar.")
        print("?"*60)
        
        user_input = input("\nPrime [ENTER] para iniciar o teste e a plataforma ou 'q' para abortar: ").strip().lower()
        if user_input == 'q':
            print("\n[TEST] Teste abortado pelo utilizador.")
            if player_proc: player_proc.terminate()
            return 
            
        # 2. LANÇA A PLATAFORMA EM SIMULTÂNEO (Usando Popen para não bloquear)
        print("\n[TEST] A lançar a plataforma principal em simultâneo...")
        platform_script = os.path.join("main_block.py") 
        if os.path.exists(platform_script):
            current_env = os.environ.copy()
            
            # Configuração correta do PYTHONPATH
            current_dir = os.path.dirname(os.path.abspath(__file__))
            current_env["PYTHONPATH"] = current_dir + os.pathsep + current_env.get("PYTHONPATH", "")
            
            # --- CORREÇÃO PARA O ERRO DO ANACONDA / SOUNDDEVICE ---
            # Vamos detetar onde está o teu ambiente conda 'plat'
            conda_env_base = "C:/Users/utilizador/anaconda3/envs/plat"
            
            # Adicionamos os caminhos binários do Conda ao PATH do subprocesso
            conda_paths = [
                conda_env_base,
                os.path.join(conda_env_base, "Library", "mingw-w64", "bin"),
                os.path.join(conda_env_base, "Library", "usr", "bin"),
                os.path.join(conda_env_base, "Library", "bin"),
                os.path.join(conda_env_base, "Scripts"),
                os.path.join(conda_env_base, "bin")
            ]
            
            # Junta tudo no PATH do sistema que a plataforma vai herdar
            current_env["PATH"] = os.pathsep.join(conda_paths) + os.pathsep + current_env.get("PATH", "")
            # ------------------------------------------------------

            print(f"[DEBUG PATH] A lançar: {platform_script}")
            
            platform_proc = subprocess.Popen(
                [sys.executable, platform_script],
                env=current_env,
                stdout=None,
                stderr=None
            )
        else:
            print(f"[AVISO] Não foi possível encontrar o script principal em: {platform_script}")
        
        # 3. Loop de Monitorização de Performance (Agora corre ENQUANTO a plataforma está aberta)
        this_process = psutil.Process()
        start_time = time.time()
        end_time = start_time + (run_duration_minutes * 60)
        
        print(f"\n[TEST] A capturar telemetria de hardware por {run_duration_minutes} minutos...")
        print("[REQUISITO]: Vá à plataforma, selecione a janela 'MockPatientVideo' e inicie a recolha.")
        
        while time.time() < end_time:
            # Se o utilizador fechar a plataforma antes dos 15 minutos, interrompe o teste mais cedo
            if platform_proc and platform_proc.poll() is not None:
                print("\n[TEST] A plataforma foi fechada pelo utilizador. A terminar monitorização...")
                break
                
            elapsed = time.time() - start_time
            
            # Registar telemetria do sistema a cada 10 segundos
            if int(elapsed) % 10 == 0:
                cpu = this_process.cpu_percent(interval=None)
                ram = this_process.memory_info().rss / (1024 * 1024)
                
                timestamp = datetime.now().strftime("%H:%M:%S")
                telemetry_log.append({
                    "Timestamp": timestamp,
                    "Elapsed_Min": round(elapsed / 60, 2),
                    "CPU_Usage_Percent": cpu,
                    "RAM_Usage_MB": round(ram, 2)
                })
                print(f" Hardware -> Minutos: {elapsed/60:.1f}/{run_duration_minutes} | CPU: {cpu}% | RAM: {ram:.1f} MB")
                
            time.sleep(1.0) 
            
    except Exception as e:
        print(f"\n[ERRO CRÍTICO NO SIMULADOR]: {e}")
        
    finally:
        print("\n[TEST] Tempo de simulação concluído ou interrompido. A fechar processos...")
        
        # 4. Limpeza: Garante que a plataforma fecha se o tempo limite de 15 min expirar
        if platform_proc and platform_proc.poll() is None:
            print("[TEST] Tempo esgotado. A fechar a plataforma...")
            platform_proc.terminate()
            platform_proc.wait()

        # 5. Limpeza do reprodutor de vídeo
        if player_proc:
            print("[MOCK] A fechar o reprodutor de vídeo simulado...")
            player_proc.terminate()
            player_proc.wait()
            
        # 6. Guardar as métricas de stresse reais obtidas DURANTE a execução
        if telemetry_log:
            df = pd.DataFrame(telemetry_log)
            os.makedirs("data/metrics", exist_ok=True)
            output_file = "data/metrics/remote_call_simulation_telemetry.csv"
            df.to_csv(output_file, index=False)
            print(f"Resultados de performance do sistema guardados em '{output_file}'.")

if __name__ == "__main__":
    VIDEO_PATH = "C:/Users/utilizador/Videos/Gravações de Ecrã/Gravação de Ecrã 2026-03-04 154800.mp4"
    run_background_simulation(VIDEO_PATH, run_duration_minutes=15)