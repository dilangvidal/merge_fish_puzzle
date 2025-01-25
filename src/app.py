import cv2
import numpy as np
import pygetwindow as gw
import mss
import time
import pyautogui  # Importar pyautogui
from ultralytics import YOLO
from threading import Thread
from queue import Queue
from JuegoMatriz import JuegoMatriz, JuegoAIAgent

# Configuración del modelo YOLO
MODEL_PATH = "../yolov11_pretrained_model/pretrained_model/weights/best.pt"
WINDOW_TITLE = "SM A356E"

# Configuración de PyAutoGUI para mayor seguridad
pyautogui.FAILSAFE = True  # Permite mover el ratón a la esquina superior izquierda para detener
pyautogui.PAUSE = 0.1  # Añade un pequeño retraso entre acciones

# Configuración de rendimiento
DISPLAY_FPS = True
MAX_QUEUE_SIZE = 3
GRID_SIZE = (6, 6)  # Matriz fija de 6x6
BORDER_SCALE = 2  # Factor de escala para las casillas del borde
VERTICAL_OFFSET = 15  # Desplazamiento vertical de la matriz (positivo = abajo, negativo = arriba)

class FrameProcessor:
    def __init__(self, grid_size=GRID_SIZE, vertical_offset=VERTICAL_OFFSET):
        self.model = YOLO(MODEL_PATH)
        self.frame_queue = Queue(maxsize=MAX_QUEUE_SIZE)
        self.result_queue = Queue(maxsize=MAX_QUEUE_SIZE)
        self.running = True
        self.clean_frame = None
        self.grid_size = grid_size
        self.vertical_offset = vertical_offset
        self.detection_grid = np.full(grid_size, '', dtype=object)
        self.detected_coordinates = []  # Lista para almacenar las coordenadas de los objetos detectados
        self.cell_size = None
        self.border_cell_size = None
        self.grid_origin = None
        self.next_piece = None
        self.process_thread = Thread(target=self._process_frames)
        self.process_thread.daemon = True
        self.process_thread.start()

    def is_border(self, y, x):
        """Verifica si una celda está en el borde de la matriz."""
        return (y == 0 or y == self.grid_size[0]-1 or 
                x == 0 or x == self.grid_size[1]-1)

    def is_corner(self, y, x):
        """Verifica si una celda es una esquina."""
        return (y == 0 and x == 0) or (y == 0 and x == 5) or \
               (y == 5 and x == 0) or (y == 5 and x == 5)

    def calculate_average_box_size(self, boxes_data):
        """Calcula el tamaño promedio de los rectángulos detectados."""
        if not boxes_data:
            return None, None
        
        widths = []
        heights = []
        
        for _, (x1, y1, x2, y2, conf, cls) in boxes_data:
            if conf > 0.80 and not self.model.names[int(cls)].startswith('next-'):
                width = x2 - x1
                height = y2 - y1
                widths.append(width)
                heights.append(height)
        
        if not widths or not heights:
            return None, None
        
        avg_size = (sum(widths) / len(widths) + sum(heights) / len(heights)) / 2
        border_size = avg_size * BORDER_SCALE  # Tamaño aumentado para bordes
        return avg_size, border_size

    def get_cell_coordinates(self, y, x):
        """Obtiene las coordenadas de una celda considerando si es borde o no."""
        if self.cell_size is None or self.border_cell_size is None:
            return 0, 0, 0, 0

        # Inicializar acumuladores para la posición
        acc_x = self.grid_origin[0]
        acc_y = self.grid_origin[1]
        
        # Sumar el ancho de las celdas anteriores
        for i in range(x):
            if i == 0 or i == self.grid_size[1]-1:
                acc_x += self.border_cell_size
            else:
                acc_x += self.cell_size
                
        for i in range(y):
            if i == 0 or i == self.grid_size[0]-1:
                acc_y += self.border_cell_size
            else:
                acc_y += self.cell_size
        
        # Determinar el tamaño de la celda actual
        width = self.border_cell_size if x == 0 or x == self.grid_size[1]-1 else self.cell_size
        height = self.border_cell_size if y == 0 or y == self.grid_size[0]-1 else self.cell_size
        
        return acc_x, acc_y, acc_x + width, acc_y + height

    def calculate_grid_origin(self, frame_shape):
        """Calcula el punto de origen para centrar la cuadrícula y aplica el desplazamiento vertical."""
        if self.cell_size is None or self.border_cell_size is None:
            return (0, 0)
        
        total_width = (self.grid_size[1]-2) * self.cell_size + 2 * self.border_cell_size
        total_height = (self.grid_size[0]-2) * self.cell_size + 2 * self.border_cell_size
        
        start_x = max(0, (frame_shape[1] - total_width) // 2)
        # Aplicar el desplazamiento vertical
        start_y = max(0, (frame_shape[0] - total_height) // 2 + self.vertical_offset)
        
        return (start_x, start_y)

    def adjust_vertical_position(self, offset_change):
        """Ajusta el desplazamiento vertical de la matriz."""
        self.vertical_offset += offset_change
    def update_detection_grid(self, frame_shape, boxes_data):
        """Actualiza la cuadrícula de detección."""
        self.detection_grid.fill('')
        self.detected_coordinates = []  # Limpiar las coordenadas previas

        # Calcular tamaños de celda
        self.cell_size, self.border_cell_size = self.calculate_average_box_size(boxes_data)
        if self.cell_size is None:
            return self.detection_grid
            
        self.grid_origin = self.calculate_grid_origin(frame_shape)
        
        detections = []
        for _, (x1, y1, x2, y2, conf, cls) in boxes_data:
            if conf > 0.80:
                label = self.model.names[int(cls)]
                if label.startswith('next-'):
                    self.next_piece = label
                    continue
                
                # Calcular el centro del objeto
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                
                # Encontrar la celda correspondiente
                found = False
                for grid_y in range(self.grid_size[0]):
                    for grid_x in range(self.grid_size[1]):
                        cell_x1, cell_y1, cell_x2, cell_y2 = self.get_cell_coordinates(grid_y, grid_x)
                        
                        if (cell_x1 <= center_x <= cell_x2 and 
                            cell_y1 <= center_y <= cell_y2):
                            if not self.is_corner(grid_y, grid_x):
                                detections.append((grid_y, grid_x, label))
                                # Agregar coordenadas a la lista
                                self.detected_coordinates.append({
                                    "label": label,
                                    "coordinates": (x1, y1, x2, y2),
                                    "grid_position": (grid_y, grid_x)
                                })
                            found = True
                            break
                    if found:
                        break
        
        # Ordenar las detecciones por posición
        detections.sort()
        
        # Colocar las etiquetas en la cuadrícula
        for grid_y, grid_x, label in detections:
            self.detection_grid[grid_y, grid_x] = label
        
        return self.detection_grid

    def draw_predictions_with_grid(self, frame, results):
        """Dibuja las predicciones y la cuadrícula de detección."""
        annotated_frame = frame.copy()
        
        # Procesar boxes_data
        boxes_data = []
        for result in results.boxes.data:
            x1, y1, x2, y2, conf, cls = result.tolist()
            if conf > 0.80:
                label = self.model.names[int(cls)]
                
                if not label.startswith('next-'):
                    area = (x2 - x1) * (y2 - y1)
                    boxes_data.append((area, (x1, y1, x2, y2, conf, cls)))
                else:
                    self.next_piece = label
        boxes_data.sort(reverse=True)
        
        # Actualizar la cuadrícula
        detection_grid = self.update_detection_grid(frame.shape, boxes_data)
        
        if self.cell_size is None:
            return annotated_frame, detection_grid
        
        # Dibujar la cuadrícula
        for y in range(self.grid_size[0]):
            for x in range(self.grid_size[1]):
                x1, y1, x2, y2 = self.get_cell_coordinates(y, x)
                
                # Dibujar el borde de la celda
                cell_color = (255, 255, 255)  # Blanco por defecto
                if not self.is_corner(y, x):
                    if detection_grid[y, x]:  # Celda ocupada
                        overlay = annotated_frame.copy()
                        cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), 
                                    (0, 255, 0), -1)
                        cv2.addWeighted(overlay, 0.3, annotated_frame, 0.7, 0, annotated_frame)
                        
                        # Dibujar la etiqueta
                        label = detection_grid[y, x]
                        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                        label_x = x1 + (x2 - x1 - label_size[0]) // 2
                        label_y = y1 + (y2 - y1 + label_size[1]) // 2
                        cv2.putText(annotated_frame, label,
                                  (int(label_x), int(label_y)),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
                    else:  # Celda vacía
                        cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), 
                                    (128, 128, 128), 1)
                
                # Resaltar celdas del borde
                if self.is_border(y, x):
                    border_color = (0, 165, 255) if not self.is_corner(y, x) else (255, 255, 255)
                    cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), 
                                border_color, 2)
        
        # Dibujar las detecciones originales
        for _, (x1, y1, x2, y2, conf, cls) in boxes_data:
            label = self.model.names[int(cls)]
            color = (148, 33, 54)
            cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(annotated_frame, 
                         (int(x1), int(y1) - 20), 
                         (int(x1) + label_size[0], int(y1)), 
                         color, -1)
            cv2.putText(annotated_frame, label, 
                       (int(x1), int(y1) - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return annotated_frame, detection_grid

    def _process_frames(self):
        while self.running:
            if not self.frame_queue.empty():
                frame = self.frame_queue.get()
                self.clean_frame = frame.copy()
                try:
                    results = self.model(frame, verbose=False)[0]
                    self.result_queue.put((self.clean_frame, results))
                except Exception as e:
                    print(f"Error en predicción YOLO: {e}")
    
    def capture_window(self):
        try:
            window = gw.getWindowsWithTitle(WINDOW_TITLE)[0]
            left, top = window.left, window.top
            width, height = window.width, window.height
            
            with mss.mss() as sct:
                monitor = {"top": top, "left": left, "width": width, "height": height}
                screenshot = sct.grab(monitor)
                return np.array(screenshot)
        except IndexError:
            print(f"Ventana '{WINDOW_TITLE}' no encontrada.")
            return None
    
    def stop(self):
        self.running = False
        if self.process_thread.is_alive():
            self.process_thread.join()
    def generate_integer_matrix(self, detections):
        # Crear una matriz vacía (6x6 para el caso del tablero)
        matrix_size = 6  # Asume que la cuadrícula es de 6x6
        matrix = [[0 for _ in range(matrix_size)] for _ in range(matrix_size)]
        
        for detection in detections:
            grid_y, grid_x = detection['grid_position']
            label = int(detection['label'])  # Convertir el label a entero
            matrix[grid_y][grid_x] = label  # Asignar el valor en la posición correspondiente
        
        return matrix
    def get_coordinates_by_position(self, detections, position):
        grid_y, grid_x = position
        for detection in detections:
            if detection['grid_position'] == (grid_y, grid_x):
                return detection['coordinates']
        return None  # Si no se encuentra, devolver None

def perform_click(window, x1, y1, x2, y2):
    """Realiza un clic en el centro del rectángulo detectado."""
    try:
        # Calcular el centro del rectángulo
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        # Ajustar las coordenadas relativas a la ventana
        screen_x = window.left + center_x
        screen_y = window.top + center_y
        
        # Mover el mouse y hacer clic
        pyautogui.moveTo(screen_x, screen_y, duration=0.2)
        pyautogui.click()
        
        # Pequeña pausa para evitar clics demasiado rápidos
        time.sleep(0.3)
        
        return True
    except Exception as e:
        print(f"Error al realizar el clic: {e}")
        return False
    
def main():
    processor = FrameProcessor(grid_size=GRID_SIZE, vertical_offset=VERTICAL_OFFSET)
    frame_times = []
    last_capture_time = 0
    min_capture_interval = 1 / 60
    min_click_interval = 1.0 
    
    try:
        window = gw.getWindowsWithTitle(WINDOW_TITLE)[0]  # Obtener la ventana una vez
      
        while True:
            current_time = time.time()
            if current_time - last_capture_time < min_capture_interval:
                continue

            if not processor.frame_queue.full():
                frame = processor.capture_window()
                if frame is None:
                    break
                
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                processor.frame_queue.put(frame)
                last_capture_time = current_time
            
            if not processor.result_queue.empty():
                start_time = time.time()
                clean_frame, results = processor.result_queue.get()
                processed_frame, detection_grid = processor.draw_predictions_with_grid(clean_frame, results)
                
                # Mostrar la matriz de detección
                print("\nMatriz de detección:")
                print(f"Posición vertical actual: {processor.vertical_offset}")
                 
                next_number = processor.next_piece
                if(next_number):
                    next_number = next_number[-1]
                board = processor.generate_integer_matrix(processor.detected_coordinates)
                print(next_number) 
                print(board)
                
                '''
                    Resuelve:
                    
                    next number = 3
                    board = [
                        [0, 3, 1, 1, 3, 0], 
                        [3, 0, 0, 0, 0, 2], 
                        [3, 0, 0, 0, 0, 3], 
                        [2, 0, 0, 0, 0, 3], 
                        [3, 0, 0, 0, 0, 2], 
                        [0, 1, 1, 2, 2, 0]
                    ]
                    
                    1. Se le envia los datos anteriores a la clase JuegoAIAgent para realice el mejor movimiento.
                    2. Se requiere obtener la cordenada en fila y columna del mejor movimiento.
                    3. Se le pasa como argumento a get_coordiantes_by_position.
                    4. Una vez obtenido las cordenadas se le envía como argumento a la función  perform_click para que haga click a la pantalla.
                '''
                
                next_number = processor.next_piece
                if next_number:
                    next_number = next_number[-1]
                board = processor.generate_integer_matrix(processor.detected_coordinates)
                print(next_number) 
                print(board)
                
                # 1. Convertir datos al formato de JuegoMatriz
                try:
                    # Crear matriz numpy reemplazando 0s con espacios
                    matriz_np = np.array(board, dtype=str)
                    matriz_np[matriz_np == '0'] = ' '
                    
                    # Crear instancia del juego
                    juego_actual = JuegoMatriz(
                        matriz_inicial=matriz_np,
                        numero_disponible=int(next_number) if next_number else 1
                    )
                    
                    # 2. Obtener mejor movimiento de la IA
                    ai_agent = JuegoAIAgent(juego_actual)
                    best_move = ai_agent.get_best_move()
                    
                    if best_move:
                        print(f"IA selecciona mover en posición: {best_move}")
                        
                        # 3. Obtener coordenadas del movimiento
                        coords = processor.get_coordinates_by_position(
                            processor.detected_coordinates, 
                            best_move
                        )
                        
                        # 4. Realizar clic si hay coordenadas válidas
                        if coords:
                            x1, y1, x2, y2 = coords
                            perform_click(window, x1, y1, x2, y2)
                        else:
                            print("¡Posición no detectable! Ajuste la vista.")
                    else:
                        print("IA no encontró movimientos válidos.")
                        
                except Exception as e:
                    print(f"Error en IA: {str(e)}")
                
                print("\n")
                
                print("\n")
                print("\nControles:")
                print("Q: Salir")
                print("W: Subir matriz")
                print("S: Bajar matriz")
                print("\n")
                
                if DISPLAY_FPS:
                    frame_time = time.time() - start_time
                    frame_times.append(frame_time)
                    if len(frame_times) > 30:
                        frame_times.pop(0)
                    fps = 1.0 / (sum(frame_times) / len(frame_times))
                    cv2.putText(processed_frame, f"FPS: {fps:.2f}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                cv2.imshow("Detección en Tiempo Real con Cuadrícula", processed_frame)
            
            # Manejo de teclas
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('w'):  # Subir matriz
                processor.adjust_vertical_position(-10)  # Ajustar -10 píxeles (subir)
            elif key == ord('s'):  # Bajar matriz
                processor.adjust_vertical_position(10)   # Ajustar +10 píxeles (bajar)
            
    finally:
        processor.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()