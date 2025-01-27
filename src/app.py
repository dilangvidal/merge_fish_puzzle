import cv2
import numpy as np
import time
import uiautomator2 as u2
from ultralytics import YOLO
from threading import Thread
from queue import Queue
from JuegoMatriz import JuegoMatriz, JuegoAIAgent

# Configuración del modelo YOLO
MODEL_PATH = "../yolov11_pretrained_model/pretrained_model/weights/best.pt"

# Configuración general
DISPLAY_FPS = False
SHOW_WINDOW = False
MAX_QUEUE_SIZE = 3
GRID_SIZE = (6, 6)
BORDER_SCALE = 2
VERTICAL_OFFSET = 73

class GameController:
    def __init__(self):
        self.device = u2.connect()
        # Obtener dimensiones reales del dispositivo
        self.device_info = self.device.info
        self.device_width = self.device_info['displayWidth']
        self.device_height = self.device_info['displayHeight']
        # print(f"Dimensiones del dispositivo: {self.device_width}x{self.device_height}")
        
    def perform_click(self, x, y, image_width, image_height):
        try:
            device_x = int((x / image_width) * self.device_width)
            device_y = int((y / image_height) * self.device_height)
        
            # print(f"Coordenadas originales: {x}, {y}")
            # print(f"Dimensiones de imagen: {image_width}x{image_height}")
            # print(f"Dimensiones de dispositivo: {self.device_width}x{self.device_height}")
            # print(f"Coordenadas convertidas: {device_x}, {device_y}")
        
            self.device.click(device_x, device_y)
            # time.sleep(1)  # Pequeña pausa después del click
            return True
        except Exception as e:
            print(f"Error ejecutando click: {e}")
            return False
        
    def get_screen(self):
        """Captura la pantalla del dispositivo con tamaño reducido"""
        try:
            # Especificar el tamaño deseado
            screen = self.device.screenshot(format='opencv')
            if screen is not None:
                # Reducir el tamaño al 50%
                scale_percent = 50
                width = int(screen.shape[1] * scale_percent / 100)
                height = int(screen.shape[0] * scale_percent / 100)
                dim = (width, height)
                return cv2.resize(screen, dim, interpolation = cv2.INTER_AREA)
            return None
        except Exception as e:
            print(f"Error capturando pantalla: {e}")
            return None

class FrameProcessor:
    def __init__(self, game_controller, grid_size=GRID_SIZE, vertical_offset=VERTICAL_OFFSET):
        self.model = YOLO(MODEL_PATH)
        self.frame_queue = Queue(maxsize=MAX_QUEUE_SIZE)
        self.result_queue = Queue(maxsize=MAX_QUEUE_SIZE)
        self.running = True
        self.clean_frame = None
        self.grid_size = grid_size
        self.vertical_offset = vertical_offset
        self.detection_grid = np.full(grid_size, '', dtype=object)
        self.detected_coordinates = []
        self.cell_size = None
        self.border_cell_size = None
        self.grid_origin = None
        self.next_piece = None
        self.game_controller = game_controller
        self.process_thread = Thread(target=self._process_frames)
        self.process_thread.daemon = True
        self.process_thread.start()

    def is_border(self, y, x):
        return (y == 0 or y == self.grid_size[0]-1 or 
                x == 0 or x == self.grid_size[1]-1)

    def is_corner(self, y, x):
        return (y == 0 and x == 0) or (y == 0 and x == 5) or \
               (y == 5 and x == 0) or (y == 5 and x == 5)

    def calculate_average_box_size(self, boxes_data):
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
        border_size = avg_size * BORDER_SCALE
        return avg_size, border_size

    def get_cell_coordinates(self, y, x):
        if self.cell_size is None or self.border_cell_size is None:
            return 0, 0, 0, 0

        acc_x = self.grid_origin[0]
        acc_y = self.grid_origin[1]
        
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
        
        width = self.border_cell_size if x == 0 or x == self.grid_size[1]-1 else self.cell_size
        height = self.border_cell_size if y == 0 or y == self.grid_size[0]-1 else self.cell_size
        
        return acc_x, acc_y, acc_x + width, acc_y + height

    def calculate_grid_origin(self, frame_shape):
        if self.cell_size is None or self.border_cell_size is None:
            return (0, 0)
        
        total_width = (self.grid_size[1]-2) * self.cell_size + 2 * self.border_cell_size
        total_height = (self.grid_size[0]-2) * self.cell_size + 2 * self.border_cell_size
        
        start_x = max(0, (frame_shape[1] - total_width) // 2)
        start_y = max(0, (frame_shape[0] - total_height) // 2 + self.vertical_offset)
        
        return (start_x, start_y)

    def adjust_vertical_position(self, offset_change):
        self.vertical_offset += offset_change

    def update_detection_grid(self, frame_shape, boxes_data):
        self.detection_grid.fill('')
        self.detected_coordinates = []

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
                
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                
                found = False
                for grid_y in range(self.grid_size[0]):
                    for grid_x in range(self.grid_size[1]):
                        cell_x1, cell_y1, cell_x2, cell_y2 = self.get_cell_coordinates(grid_y, grid_x)
                        
                        if (cell_x1 <= center_x <= cell_x2 and 
                            cell_y1 <= center_y <= cell_y2):
                            if not self.is_corner(grid_y, grid_x):
                                detections.append((grid_y, grid_x, label))
                                self.detected_coordinates.append({
                                    "label": label,
                                    "coordinates": (x1, y1, x2, y2),
                                    "grid_position": (grid_y, grid_x)
                                })
                            found = True
                            break
                    if found:
                        break
        
        detections.sort()
        
        for grid_y, grid_x, label in detections:
            self.detection_grid[grid_y, grid_x] = label
        
        return self.detection_grid

    def draw_predictions_with_grid(self, frame, results):
        annotated_frame = frame.copy()
        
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
        
        detection_grid = self.update_detection_grid(frame.shape, boxes_data)
        
        if self.cell_size is None:
            return annotated_frame, detection_grid
        
        for y in range(self.grid_size[0]):
            for x in range(self.grid_size[1]):
                x1, y1, x2, y2 = self.get_cell_coordinates(y, x)
                
                cell_color = (255, 255, 255)
                if not self.is_corner(y, x):
                    if detection_grid[y, x]:
                        overlay = annotated_frame.copy()
                        cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), 
                                    (0, 255, 0), -1)
                        cv2.addWeighted(overlay, 0.3, annotated_frame, 0.7, 0, annotated_frame)
                        
                        label = detection_grid[y, x]
                        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                        label_x = x1 + (x2 - x1 - label_size[0]) // 2
                        label_y = y1 + (y2 - y1 + label_size[1]) // 2
                        cv2.putText(annotated_frame, label,
                                  (int(label_x), int(label_y)),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
                    else:
                        cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), 
                                    (128, 128, 128), 1)
                
                if self.is_border(y, x):
                    border_color = (0, 165, 255) if not self.is_corner(y, x) else (255, 255, 255)
                    cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), 
                                border_color, 2)
        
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
    
    def capture_frame(self):
        return self.game_controller.get_screen()
    
    def stop(self):
        self.running = False
        if self.process_thread.is_alive():
            self.process_thread.join()

    def generate_integer_matrix(self, detections):
        matrix_size = 6
        matrix = [[0 for _ in range(matrix_size)] for _ in range(matrix_size)]
        
        for detection in detections:
            grid_y, grid_x = detection['grid_position']
            label = int(detection['label'])
            matrix[grid_y][grid_x] = label
        
        return matrix

    def get_coordinates_by_position(self, detections, position):
        grid_y, grid_x = position
        for detection in detections:
            if detection['grid_position'] == (grid_y, grid_x):
                return detection['coordinates']
        return None

def execute_click_logic(current_board, current_next, processor, game_controller, frame_shape):
    try:
        matriz_np = np.array(current_board, dtype=str)
        matriz_np[matriz_np == '0'] = ' '
        
        juego = JuegoMatriz(
            matriz_inicial=matriz_np,
            numero_disponible=int(current_next) if current_next else 1
        )
        
        mejor_movimiento = JuegoAIAgent(juego).get_best_move()
        
        if mejor_movimiento:
            coordenadas = processor.get_coordinates_by_position(
                processor.detected_coordinates,
                mejor_movimiento
            )
            
            if coordenadas:
                x1, y1, x2, y2 = coordenadas
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                return game_controller.perform_click(
                    center_x, 
                    center_y, 
                    frame_shape[1],  # width
                    frame_shape[0]   # height
                )
                
    except Exception as e:
        print(f"Error en lógica de click: {str(e)}")
    
    return False

def main():
    try:
        # Inicializar el controlador del juego y el procesador
        game_controller = GameController()
        processor = FrameProcessor(game_controller=game_controller)
        
        # Configuración de FPS y captura
        frame_times = []
        last_capture_time = 0
        min_capture_interval = 1 / 60

        # Variables de estado
        prev_board = None
        prev_next = None

        while True:
            current_time = time.time()
            
            # Captura del frame
            if current_time - last_capture_time >= min_capture_interval:
                if not processor.frame_queue.full():
                    frame = processor.capture_frame()
                    if frame is not None:
                        processor.frame_queue.put(frame)
                        last_capture_time = current_time
            
            # Procesamiento del frame
            if not processor.result_queue.empty():
                start_time = time.time()
                clean_frame, results = processor.result_queue.get()
                processed_frame, detection_grid = processor.draw_predictions_with_grid(clean_frame, results)
                
                current_next = processor.next_piece[-1] if (processor.next_piece and 
                                                           processor.next_piece.startswith('next-')) else None
                current_board = processor.generate_integer_matrix(processor.detected_coordinates)
                
                if current_board is not None and current_next is not None:
                    # Estado inicial
                    if prev_board is None:
                        # print("Estado inicial detectado:")
                        # print(f"Next: {current_next}")
                        # print("Board:", current_board)
                        if execute_click_logic(current_board, current_next, processor, game_controller, clean_frame.shape):
                            prev_board = current_board
                            prev_next = current_next
                    
                    # Cambio de estado detectado
                    elif (current_board != prev_board) or (current_next != prev_next):
                        # print("\nCambio de estado detectado:")
                        # print(f"Next anterior: {prev_next} -> Nuevo: {current_next}")
                        # print("Board anterior:", prev_board)
                        # print("Board nuevo:", current_board)
                        if execute_click_logic(current_board, current_next, processor, game_controller, clean_frame.shape):
                            prev_board = current_board
                            prev_next = current_next

                # Mostrar FPS si está activado
                if DISPLAY_FPS:
                    frame_time = time.time() - start_time
                    frame_times.append(frame_time)
                    if len(frame_times) > 30:
                        frame_times.pop(0)
                    fps = 1.0 / (sum(frame_times) / len(frame_times))
                    cv2.putText(processed_frame, f"FPS: {fps:.2f}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                if SHOW_WINDOW:
                    scale_percent = 50  # porcentaje del tamaño original
                    width = int(processed_frame.shape[1] * scale_percent / 100)
                    height = int(processed_frame.shape[0] * scale_percent / 100)
                    dim = (width, height)
                    resized_frame = cv2.resize(processed_frame, dim, interpolation = cv2.INTER_AREA)
                    cv2.imshow("Detección en Tiempo Real", resized_frame)
            
            # Control de teclas
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('w'):
                processor.adjust_vertical_position(-10)
            elif key == ord('s'):
                processor.adjust_vertical_position(10)
            
    finally:
        processor.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()