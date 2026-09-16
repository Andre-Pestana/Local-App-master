"""
Filename: performance_test.py
Versão Otimizada para Tese de Mestrado (2026)
"""
import time
import subprocess
import os
import sys
import psutil
import pandas as pd
from datetime import datetime

def launch_mock_patient_video(video_path):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Vídeo de teste não encontrado em: {video_path}")
        
    print("\n[MOCK] A inicializar o vídeo do 'Paciente Simulado' em loop...")
    player_env = os.environ.copy()
    player_env["SDL_AUDIODRIVER"] = "wasapi"
    player_env["SDL_AUDIO_DEVICE_NAME"] = "CABLE Input (2- VB-Audio Virtual Cable)"
    
    cmd = ["ffplay", "-window_title", "MockPatientVideo", "-loop", "0", "-noborder", video_path]
    player_process = subprocess.Popen(cmd, env=player_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
        player_proc = launch_mock_patient_video(video_stimulus_path)
        
        print("\n" + "?"*60)
        print("[VERIFICAÇÃO DE LOOP]: A janela 'MockPatientVideo' abriu com sucesso?")
        print("Confirma se o vídeo está a dar e em loop infinito antes de continuar.")
        print("?"*60)
        
        user_input = input("\nPrime [ENTER] para iniciar o teste e a plataforma ou 'q' para abortar: ").strip().lower()
        if user_input == 'q':
            if player_proc: player_proc.terminate()
            return 
            
        print("\n[TEST] A lançar a plataforma principal em simultâneo...")
        platform_script = os.path.join("main_block.py") 
        if os.path.exists(platform_script):
            current_env = os.environ.copy()
            current_dir = os.path.dirname(os.path.abspath(__file__))
            current_env["PYTHONPATH"] = current_dir + os.pathsep + current_env.get("PYTHONPATH", "")
            
            conda_env_base = "C:/Users/utilizador/anaconda3/envs/plat"
            conda_paths = [
                conda_env_base,
                os.path.join(conda_env_base, "Library", "mingw-w64", "bin"),
                os.path.join(conda_env_base, "Library", "usr", "bin"),
                os.path.join(conda_env_base, "Library", "bin"),
                os.path.join(conda_env_base, "Scripts"),
                os.path.join(conda_env_base, "bin")
            ]
            current_env["PATH"] = ossep_paths = os.pathsep.join(conda_paths) + os.pathsep + current_env.get("PATH", "")
            
            platform_proc = subprocess.Popen(
                [sys.executable, platform_script],
                env=current_env
            )
        
        start_time = time.time()
        end_time = start_time + (run_duration_minutes * 60)
        
        print(f"\n[TEST] A capturar telemetria de hardware por {run_duration_minutes} minutos...")
        
        # Inicialização não-bloqueante do psutil
        try:
            main_p = psutil.Process(platform_proc.pid)
            # Primeira chamada sem intervalo inicializa o contador interno de CPU (Crucial!)
            main_p.cpu_percent(interval=None)
        except (psutil.NoSuchProcess, AttributeError):
            main_p = None

        last_log_time = 0
        child_procs = {}

        while time.time() < end_time:
            if platform_proc and platform_proc.poll() is not None:
                print("\n[TEST] A plataforma foi fechada pelo utilizador. A terminar monitorização...")
                break
                
            elapsed = time.time() - start_time
            
            # Executa estritamente a cada 10 segundos sem derivas temporais
            if int(elapsed) % 10 == 0 and int(elapsed) != last_log_time:
                last_log_time = int(elapsed)
                total_cpu = 0.0
                total_ram = 0.0
                
                if main_p and main_p.is_running():
                    try:
                        # CORREÇÃO: interval=None não bloqueia o loop principal do Python
                        total_cpu += main_p.cpu_percent(interval=None)
                        total_ram += main_p.memory_info().rss

                        current_children = main_p.children(recursive=True)
                        current_pids = set()

                        for child in current_children:
                            current_pids.add(child.pid)
                            try:
                                if child.pid not in child_procs:
                                    # New child: cache it and prime its CPU baseline.
                                    # This first reading is thrown away on purpose - psutil
                                    # needs a prior call on THIS SAME object to compute a delta.
                                    child_procs[child.pid] = child
                                    child_procs[child.pid].cpu_percent(interval=None)
                                else:
                                    cached_child = child_procs[child.pid]
                                    if cached_child.is_running():
                                        total_cpu += cached_child.cpu_percent(interval=None)
                                        total_ram += cached_child.memory_info().rss
                            except (psutil.NoSuchProcess, psutil.AccessDenied):
                                child_procs.pop(child.pid, None)

                        # Prune cached processes that exited since the last tick
                        for pid in list(child_procs.keys()):
                            if pid not in current_pids:
                                child_procs.pop(pid, None)

                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        main_p = None
                
                # Mapeamento do impacto sistémico real (Métricas cruciais para o Júri)
                system_cpu_total = psutil.cpu_percent(interval=None)
                ram_mb = total_ram / (1024 * 1024)
                
                timestamp = datetime.now().strftime("%H:%M:%S")
                num_children = len(main_p.children(recursive=True)) if main_p and main_p.is_running() else 0
                telemetry_log.append({
                    "Timestamp": timestamp,
                    "Elapsed_Min": round(elapsed / 60, 2),
                    "Platform_CPU_Percent": round(total_cpu, 1),
                    "Platform_RAM_MB": round(ram_mb, 1),
                    "System_Global_CPU": round(system_cpu_total, 1),
                    "Num_Children": num_children,
                })
                
                print(f" Hardware -> Minutos: {elapsed/60:.1f}/{run_duration_minutes} | Plataforma CPU: {total_cpu:.1f}% | RAM: {ram_mb:.1f} MB | CPU Global Sistema: {system_cpu_total:.1f}%")
                        
            time.sleep(0.5) # Amostragem suave de verificação de fecho
            
    except Exception as e:
        print(f"\n[ERRO CRÍTICO NO SIMULADOR]: {e}")
        
    finally:
        print("\n[TEST] Tempo de simulação concluído ou interrompido. A fechar processos...")
        if platform_proc and platform_proc.poll() is None:
            platform_proc.terminate()
            platform_proc.wait()

        if player_proc:
            player_proc.terminate()
            player_proc.wait()
            
        if telemetry_log:
            df = pd.DataFrame(telemetry_log)
            os.makedirs("data/metrics", exist_ok=True)
            output_file = "data/metrics/remote_call_simulation_telemetry.csv"
            df.to_csv(output_file, index=False)
            
            # --- SUMÁRIO CIENTÍFICO AUTOMÁTICO PARA A TESE ---
            print("\n" + "="*40)
            print("   SUMÁRIO DE PERFORMANCE PARA A TESE")
            print("="*40)
            print(f"Média de Consumo de RAM: {df['Platform_RAM_MB'].mean():.1f} MB")
            print(f"Pico Máximo de RAM alcançado: {df['Platform_RAM_MB'].max():.1f} MB")
            print(f"Média de Carga de CPU da Plataforma: {df['Platform_CPU_Percent'].mean():.1f}%")
            print(f"Impacto Médio no Sistema Operativo: {df['System_Global_CPU'].mean():.1f}%")
            print(f"Resultados detalhados gravados em: {output_file}\n")

if __name__ == "__main__":
    VIDEO_PATH = r"C:/Users/utilizador/Desktop/Cobaias/teste_performance.mp4"
    # VIDEO_PATH = r"C:/Users/utilizador/Downloads/vid.mp4"
    run_background_simulation(VIDEO_PATH, run_duration_minutes=60)