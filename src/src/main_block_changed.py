import sys, time, os
import traceback
import multiprocessing
from PyQt5.QtWidgets import QApplication, QDialog, QMessageBox, QInputDialog
import shutil
# Dependency imports
from astropy import conf

# Local imports
from multi_processor import MultiModalProcessor
from input_windows import StartupWindow, ScreenRegionSelector, FileBrowser, StartProcessingDialog, progress_window, ExtraSettingsWindow
from window_select import WindowSelector

from config import BASE_DIR, CACHE_DIR_SRC, CACHE_DIR_APP, logger_main


if __name__ == "__main__":
    #######################################################################
    # Clear cache to avoid OOM errors
    for filename in os.listdir(f"{BASE_DIR}/{CACHE_DIR_SRC}"):
        file_path = os.path.join(f"{BASE_DIR}/{CACHE_DIR_SRC}", filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)  # remove file or symlink
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)  # remove subdirectory
        except Exception as e:
            logger_main.error(f"Could not delete {file_path}: {e}")

    for filename in os.listdir(f"{BASE_DIR}/{CACHE_DIR_APP}"):
        file_path = os.path.join(f"{BASE_DIR}/{CACHE_DIR_APP}", filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)  # remove file or symlink
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)  # remove subdirectory
        except Exception as e:
            logger_main.error(f"Could not delete {file_path}: {e}")
    #######################################################################
    
    try:
        # Run the main function
        multiprocessing.freeze_support()
        # 0. Initialize QApplication
        logger_main.debug("Creating QApplication...")
        app = QApplication(sys.argv)
        
        # 1. Get Initial User Choices
        logger_main.debug("Showing StartupWindow...")
        subject_dialog = StartupWindow()
        if subject_dialog.exec_() != QDialog.Accepted:
            logger_main.debug("Startup cancelled by user. Exiting.")
            sys.exit() # Exit the function 

        selected_subject_data, selected_video_source = subject_dialog.get_selected_subject()
        selected_mic = subject_dialog.get_selected_mic()
        selected_camera = subject_dialog.get_selected_camera()
        research_options = subject_dialog.get_research_mode()

        # 2. Handle Video Source Inputs
        selected_file   = None
        selected_region = {"top": 95, "left": 1055, "width": 760, "height": 430} # Top-left corner 

        selected_window_title = None

        if selected_video_source == "screen_capture":
            reply = QMessageBox.question(subject_dialog, 
                                        "Region Selector", 
                                        "Do you want to redefine the screen region?", 
                                        QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.Yes:
                region_dialog = ScreenRegionSelector()
                if region_dialog.exec_() == QDialog.Accepted:
                    selected_region = region_dialog.get_region()
                else:
                    logger_main.debug("Region selection cancelled. Using default region.")       

        elif selected_video_source == "video_file":
            file_dialog = FileBrowser()
            if file_dialog.exec_() == QDialog.Accepted:
                selected_file = file_dialog.get_file_path()
            else:
                QMessageBox.critical(None, "File Error", "No file selected. Exiting.")
                sys.exit()
        
        elif selected_video_source == "window_capture":
            selected_window_title = WindowSelector.select_window_title(subject_dialog)
            if not selected_window_title:
                QMessageBox.critical(None, "Window Error", "No window selected. Exiting.")
                sys.exit()
            logger_main.debug(f"Selected window title: {selected_window_title!r}")
        
        # 3. Handle Research Mode Options
        video_config  = {'print_results': True}
        audio_config  = True
        research_mode = False
        save_to_db    = False
        save_plots    = False

        if research_options:
            research_dialog = ExtraSettingsWindow()
            if research_dialog.exec_() == QDialog.Accepted:
                video_config, audio_config = research_dialog.get_config()
                research_mode, save_to_db, save_plots = research_dialog.get_save_data()
                if research_mode:
                    selected_subject_data.update(research_dialog.get_groundtruth_files())

            else:
                action = research_dialog.get_close_action()
                if action == "exit":
                    logger_main.debug("Window closed. Exiting application.")
                    sys.exit()
                else:
                    logger_main.debug("Research settings cancelled. Using defaults.")
        
        # 4. Initialize MultiModalProcessor (Main GUI Window)
        logger_main.debug("Setting up MultiModalProcessor...")
        t = time.time()
        Processor = MultiModalProcessor(app, 
                                        subject_data=selected_subject_data,
                                        save_to_db=save_to_db,
                                        save_plots=save_plots,
                                        research_mode=research_mode,
                                        research_interval=3600
                                        )
        logger_main.debug(f"MultiModalProcessor created in {round(time.time() - t)} seconds")

        # 5. Launch Progress Bar
        shutdown_event = multiprocessing.Event()
        progress_process = multiprocessing.Process(target=progress_window, args=(shutdown_event,))
        progress_process.start()

        # 6. Setup Processors
        try:
            # 6.1. Setup Video Processor
            logger_main.debug("Setting up Video Processor...")
            t1 = time.time()
            Processor.setup_video_processor(
                video_source_type=selected_video_source,
                file_path=selected_file,
                screen_region=selected_region,
                camera_index=selected_camera,
                window_title=selected_window_title,
                **video_config
                )
            logger_main.debug(f"VideoProcessor setup in {round(time.time() - t1)} seconds")

            # 6.2. Setup Audio Processor
            if audio_config:
                logger_main.debug("Setting up Audio Processor...")
                t2 = time.time()
                Processor.setup_audio_processor(audio_source_type=selected_video_source,
                                                filename=selected_file,
                                                process_interval=2000, 
                                                format='float32',
                                                index=selected_mic, 
                                                channels=1, 
                                                samplerate=16000, 
                                                frames_per_buffer=512,
                                                prints=video_config['print_results']
                                                )
                logger_main.debug(f"AudioProcessor setup in {round(time.time() - t2)} seconds")
            
        # 7. Signal Progress Bar to Finish
        finally:
            shutdown_event.set()
            progress_process.join(timeout=5)
            if progress_process.is_alive():
                progress_process.terminate()
                progress_process.join()

        # 8. Final Confirmation to Start Processing
        confirmation = StartProcessingDialog()
        if confirmation.exec_() == QDialog.Accepted:
            Processor.start_processing()
        else:
            Processor.close()
            logger_main.debug("Processing cancelled by user.")
    
    except Exception as e:
        logger_main.error(f"An unhandled error occurred: {e}")
        logger_main.error(f"Traceback: {traceback.format_exc()}")
        
        QMessageBox.critical(None, "Fatal Error", 
                             f"A critical error occurred:\n{e}\n\nSee console for more details.")

# Terminal command for executable creation: (--noconsole hides the console window)
#pyinstaller --collect-data=spectrum --collect-data=nolds --hidden-import=multiprocessing --hidden-import=PyQt5.sip --hidden-import=PyQt5.QtCore --hidden-import=PyQt5.QtWidgets --icon=meeting_icon2.ico --onefile src/main_block.py
#pyinstaller seems to need the folder to be excluded from the windows virus check - https://stackoverflow.com/questions/77239487/win32ctypes-pywin32-pywintypes-error-when-using-pyinstaller-in-vs-code-possib
