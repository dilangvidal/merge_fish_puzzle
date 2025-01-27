import random
import numpy as np
import pygame
import sys

class JuegoAIAgent:
    def __init__(self, game):
        self.game = game
        self.base_valid_positions = self.generate_base_valid_positions()

    def generate_base_valid_positions(self):
        valid = []
    
        # Verificar columnas para bordes superior e inferior
        for j in range(1, 5):
            # Usar dirección hacia abajo (desde borde superior) para verificar columna
            if not self.game.verificar_fila_columna_llena((0, j), (1, 0)):
                valid.extend([(0, j), (5, j)])  # Añade ambos extremos de la columna
    
        # Verificar filas para bordes laterales
        for i in range(1, 5):
            # Usar dirección hacia derecha (desde borde izquierdo) para verificar fila
            if not self.game.verificar_fila_columna_llena((i, 0), (0, 1)):
                valid.extend([(i, 0), (i, 5)])  # Añade ambos extremos de la fila
    
        return valid
    
    def get_valid_border_positions(self):
        # La lista base ya está pre-filtrada
        return [pos for pos in self.base_valid_positions if self.game.obtener_direccion_movimiento(pos) is not None]

    def get_best_move(self):
        valid_positions = self.get_valid_border_positions()
        if not valid_positions:
            return None  # No hay movimientos válidos

        best_move = None
        best_heuristic = -float('inf')
        
        for pos in valid_positions:
            simulated_game = self.simulate_move(pos)
            if simulated_game is None:
                continue
            
            heuristic = self.calculate_heuristic(simulated_game)
            
            if heuristic > best_heuristic:
                best_heuristic = heuristic
                best_move = pos
        
        return best_move

    def simulate_move(self, pos):
        # Verificar nuevamente si la posición es válida antes de simular
        dir_mov = self.game.obtener_direccion_movimiento(pos)
        if not dir_mov or self.game.verificar_fila_columna_llena(pos, dir_mov):
            return None

        # Resto del código de simulación igual...
        matriz_copy = self.game.matriz.copy()
        nuevo_numero = self.game.nuevo_numero
        simulated_game = JuegoMatriz(matriz_inicial=matriz_copy, numero_disponible=nuevo_numero)
        simulated_game.combo = self.game.combo
        simulated_game.puntaje = self.game.puntaje
        simulated_game.hubo_conexion_anterior = self.game.hubo_conexion_anterior
        
        success, _ = simulated_game.mover_numero(pos)
        return simulated_game if success else None


    def calculate_heuristic(self, simulated_game):
        delta_score = simulated_game.puntaje - self.game.puntaje
        combo = simulated_game.combo
        empty_cells = np.count_nonzero(simulated_game.matriz[1:5, 1:5] == ' ')
        
        potential_groups = self.count_potential_groups(simulated_game.matriz)
        combo_potential = self.calculate_combo_potential(simulated_game)
        highest_number = self.get_highest_number(simulated_game.matriz)
        
        weights = {
            'delta_score': 2.0,
            'combo': 3.0,
            'empty_cells': 0.7,
            'potential_groups': 1.2,
            'combo_potential': 0.8,
            'highest_number': 0.5
        }
        
        return (
            delta_score * weights['delta_score'] +
            combo * weights['combo'] +
            empty_cells * weights['empty_cells'] +
            potential_groups * weights['potential_groups'] +
            combo_potential * weights['combo_potential'] +
            highest_number * weights['highest_number']
        )

    def count_potential_groups(self, matriz):
        internal = matriz[1:5, 1:5]
        count = 0
        
        for i in range(4):
            for j in range(4):
                if internal[i][j] == ' ':
                    continue
                current = internal[i][j]
                # Verificar derecha y abajo para evitar duplicados
                if j < 3 and current == internal[i][j+1]:
                    count += 1
                if i < 3 and current == internal[i+1][j]:
                    count += 1
        return count

    def calculate_combo_potential(self, simulated_game):
        if simulated_game.hubo_conexion_anterior:
            return 2.0
        else:
            return -1.0 if simulated_game.combo > 1 else 0

    def get_highest_number(self, matriz):
        internal = matriz[1:5, 1:5]
        numbers = [int(x) for x in internal.flatten() if x != ' ']
        return max(numbers) if numbers else 0

    def has_high_number_near(self, matriz, pos):
        i, j = pos
        dir_mov = self.game.obtener_direccion_movimiento(pos)
        if not dir_mov:
            return False
            
        di, dj = dir_mov
        target_i = i + di
        target_j = j + dj
        
        # Verificar 3 celdas en la dirección del movimiento
        for _ in range(3):
            if 1 <= target_i <= 4 and 1 <= target_j <= 4:
                if matriz[target_i][target_j] in ['5', '6']:
                    return True
            target_i += di
            target_j += dj
            
        return False

class JuegoMatriz:
    def __init__(self, matriz_inicial=None, numero_disponible=None):
        """
        Inicializa el juego con una matriz 6x6 vacía o una proporcionada
        Args:
            matriz_inicial: Matriz 6x6 opcional para inicializar el juego
            numero_disponible: Número inicial disponible opcional
        """
        if matriz_inicial is not None:
            # Verificar que la matriz tenga las dimensiones correctas
            if matriz_inicial.shape != (6, 6):
                raise ValueError("La matriz inicial debe ser de 6x6")
            self.matriz = matriz_inicial.copy()
        else:
            # Inicializar matriz 6x6 con espacios vacíos
            self.matriz = np.full((6, 6), ' ')
            self.llenar_bordes()
            
        self.nuevo_numero = numero_disponible if numero_disponible is not None else self.generar_nuevo_numero()
        self.max_nivel = 9  # Nivel máximo al que puede llegar un número
        self.combo = 1  # Valor inicial del combo
        self.puntaje = 0  # Puntaje inicial
        self.hubo_conexion_anterior = False  # Para controlar el combo
    
    def llenar_bordes(self):
        # Dejar esquinas vacías
        # Llenar bordes superiores e inferiores (excepto esquinas)
        for j in range(1, 5):
            self.matriz[0][j] = str(random.randint(1, 3))
            self.matriz[5][j] = str(random.randint(1, 3))
        
        # Llenar bordes laterales (excepto esquinas)
        for i in range(1, 5):
            self.matriz[i][0] = str(random.randint(1, 3))
            self.matriz[i][5] = str(random.randint(1, 3))
    
    def generar_nuevo_numero(self):
        return random.randint(1, 4)
    
    def obtener_direccion_movimiento(self, pos):
        i, j = pos
        # Verificar si es borde superior
        if i == 0:
            return (1, 0)  # Mover hacia abajo
        # Verificar si es borde inferior
        elif i == 5:
            return (-1, 0)  # Mover hacia arriba
        # Verificar si es borde izquierdo
        elif j == 0:
            return (0, 1)  # Mover hacia la derecha
        # Verificar si es borde derecho
        elif j == 5:
            return (0, -1)  # Mover hacia la izquierda
        return None

    def verificar_posicion_valida(self, pos):
        i, j = pos
        # Verificar si es una posición del borde (excluyendo esquinas)
        if (i == 0 or i == 5) and (1 <= j <= 4):  # Bordes superior e inferior
            return True
        if (j == 0 or j == 5) and (1 <= i <= 4):  # Bordes laterales
            return True
        return False
    
    def verificar_fila_columna_llena(self, pos, dir_mov):
        i, j = pos
        di, dj = dir_mov
        if di != 0:  # Movimiento vertical (columnas)
            # Verificar solo las celdas internas (1-4) en la columna j
            return all(cell != ' ' for cell in self.matriz[1:5, j])
        else:  # Movimiento horizontal (filas)
            # Verificar solo las celdas internas (1-4) en la fila i
            return all(cell != ' ' for cell in self.matriz[i, 1:5])

    def encontrar_primera_posicion_vacia(self, i, j, dir_mov):
        di, dj = dir_mov
        nueva_i, nueva_j = i + di, j + dj
        
        # Buscar la primera posición vacía en la dirección del movimiento
        while 1 <= nueva_i <= 4 and 1 <= nueva_j <= 4:
            if self.matriz[nueva_i][nueva_j] == ' ':
                return nueva_i, nueva_j
            nueva_i += di
            nueva_j += dj
            
        return None, None

    def mover_numero(self, pos):
        if not self.verificar_posicion_valida(pos):
            return False, "Posición no válida. Debe ser una posición en el borde (no esquina)."
        
        i, j = pos
        dir_mov = self.obtener_direccion_movimiento(pos)
        
        if dir_mov is None:
            return False, "No se puede determinar la dirección del movimiento."
        
        if self.verificar_fila_columna_llena(pos, dir_mov):
            return False, "La fila o columna está llena."
            
        # Obtener el número a mover del borde
        numero_mover = self.matriz[i][j]
        di, dj = dir_mov
        
        # Encontrar la última posición no vacía o el límite del tablero
        ultima_pos = None
        temp_i, temp_j = i + di, j + dj
        
        while 1 <= temp_i <= 4 and 1 <= temp_j <= 4:
            if self.matriz[temp_i][temp_j] == ' ':
                break
            ultima_pos = (temp_i, temp_j)
            temp_i += di
            temp_j += dj
        
        # Si no encontramos un espacio vacío dentro de los límites, no podemos mover
        if not (1 <= temp_i <= 4 and 1 <= temp_j <= 4):
            return False, "No hay espacio disponible en esa dirección."
            
        # Mover los números en cascada
        actual_i, actual_j = temp_i, temp_j
        while (actual_i - di, actual_j - dj) != (i, j):
            prev_i, prev_j = actual_i - di, actual_j - dj
            if 1 <= prev_i <= 4 and 1 <= prev_j <= 4:
                self.matriz[actual_i][actual_j] = self.matriz[prev_i][prev_j]
            actual_i, actual_j = prev_i, prev_j
        
        # Mover el número del borde a la primera posición interna
        primera_pos_i, primera_pos_j = i + di, j + dj
        self.matriz[primera_pos_i][primera_pos_j] = numero_mover
        
        # Colocar el nuevo número en el borde
        self.matriz[i][j] = str(self.nuevo_numero)
        
        # Verificar combinaciones en la posición donde terminó el último número
        self.verificar_combinaciones(primera_pos_i, primera_pos_j)
        
        # Generar nuevo número para la siguiente jugada
        self.nuevo_numero = self.generar_nuevo_numero()
        return True, "Movimiento realizado con éxito."

    def obtener_grupo_conectado(self, i, j, numero):
        """
        Encuentra todos los números iguales que forman un camino conectado
        usando solo conexiones directas (arriba, abajo, izquierda, derecha)
        """
        def flood_fill(i, j, numero_str, visitados):
            if not (1 <= i <= 4 and 1 <= j <= 4):  # Solo dentro del área 4x4
                return set()
            if (i, j) in visitados or self.matriz[i][j] != numero_str:
                return set()
                
            grupo = {(i, j)}
            visitados.add((i, j))
            
            # Verificar solo en las 4 direcciones directas
            for di, dj in [(0, 1), (1, 0), (0, -1), (-1, 0)]:  # derecha, abajo, izquierda, arriba
                nuevo_i, nuevo_j = i + di, j + dj
                grupo.update(flood_fill(nuevo_i, nuevo_j, numero_str, visitados))
                    
            return grupo
        
        visitados = set()
        numero_str = str(numero)
        grupo = flood_fill(i, j, numero_str, visitados)
        
        # Solo retornar el grupo si tiene 3 o más números conectados
        return grupo if len(grupo) >= 3 else set()
    def verificar_combinaciones(self, i, j):
        """
        Verifica y combina números iguales conectados en todo el tablero 4x4.
        Muestra la posición del último número empujado.
        
        Args:
            i (int): Fila del último número empujado
            j (int): Columna del último número empujado
        """
        # print(f"\nÚltimo número empujado en posición: ({i}, {j})")
        
        # Obtener el número en la posición actual
        numero_actual = self.matriz[i][j]
        if numero_actual == ' ':
            return False

        # Verificar todo el tablero 4x4
        conexiones_encontradas = False
        grupos_procesados = set()  # Para evitar procesar el mismo grupo más de una vez
        
        # Recorrer todo el tablero interno 4x4
        for fila in range(1, 5):
            for columna in range(1, 5):
                # Saltamos las posiciones vacías y grupos ya procesados
                if self.matriz[fila][columna] == ' ' or (fila, columna) in grupos_procesados:
                    continue
                    
                grupo = self.obtener_grupo_conectado(fila, columna, self.matriz[fila][columna])
                
                if len(grupo) >= 3:  # Si encontramos un grupo válido
                    # Añadir todas las posiciones del grupo a grupos_procesados
                    grupos_procesados.update(grupo)
                    
                    # Calcular puntaje
                    num_conectados = len(grupo)
                    valor_numero = int(self.matriz[fila][columna])
                    puntos = num_conectados * valor_numero * self.combo
                    self.puntaje += puntos
                    
                    # Actualizar combo
                    if self.hubo_conexion_anterior:
                        self.combo += 1
                    self.hubo_conexion_anterior = True
                    conexiones_encontradas = True
                    
                    # print(f"\nGrupo encontrado en posición inicial: ({fila}, {columna})")
                    # print(f"Posiciones del grupo: {sorted(grupo)}")
                    
                    # Si los números son 6, solo eliminarlos
                    if self.matriz[fila][columna] == '6':
                        for pos_i, pos_j in grupo:
                            self.matriz[pos_i][pos_j] = ' '
                        print(f"¡Conexión! {num_conectados} números 6 eliminados")
                    else:
                        # Incrementar el número en la última posición
                        nuevo_nivel = min(int(self.matriz[fila][columna]) + 1, self.max_nivel)
                        # Usar la posición más cercana al último número empujado como referencia
                        ultima_pos = min(grupo, key=lambda pos: abs(pos[0] - i) + abs(pos[1] - j))
                        
                        for pos_i, pos_j in grupo:
                            # print({'i': pos_i, 'j': pos_j, 'value': self.matriz[pos_i][pos_j], 
                            #       'last_i': ultima_pos[0], 'last_j': ultima_pos[1]})
                            self.matriz[pos_i][pos_j] = ' '
                        
                        self.matriz[ultima_pos[0]][ultima_pos[1]] = str(nuevo_nivel)
                        # print(f"¡Conexión! {num_conectados} números {valor_numero} conectados")
                        # print(f"Nuevo número {nuevo_nivel} colocado en: ({ultima_pos[0]}, {ultima_pos[1]})")
                    
                    # print(f"Puntos ganados: {puntos} (Combo x{self.combo})")
                    # print(f"Puntaje total: {self.puntaje}")

        if not conexiones_encontradas:
            # Reiniciar combo si no hubo conexión
            self.combo = 1
            self.hubo_conexion_anterior = False
            # print("No se encontraron conexiones en esta jugada")
        
        return conexiones_encontradas
    def mostrar_matriz(self):
        print("\nMatriz actual:")
        for fila in self.matriz:
            print(" ".join(str(x).center(3) for x in fila))
        print(f"\nNuevo número disponible: {self.nuevo_numero}")
        print(f"Combo actual: x{self.combo}")
        print(f"Puntaje total: {self.puntaje}")

class JuegoMatrizGUI(JuegoMatriz):
    def __init__(self, matriz_inicial=None, numero_disponible=None):
        super().__init__(matriz_inicial, numero_disponible)
        pygame.init()
        
        # Configuración de la ventana
        self.CELL_SIZE = 80
        self.MARGIN = 5
        self.GRID_SIZE = 6
        self.WINDOW_SIZE = self.CELL_SIZE * self.GRID_SIZE + self.MARGIN * (self.GRID_SIZE + 1)
        self.INFO_HEIGHT = 100
        
        # Colores
        self.COLORS = {
            'background': (240, 240, 240),
            'grid': (200, 200, 200),
            'text': (0, 0, 0),
            'empty': (255, 255, 255),
            '1': (173, 216, 230),  # Celeste claro
            '2': (135, 206, 235),  # Celeste
            '3': (0, 191, 255),    # Azul claro
            '4': (30, 144, 255),   # Azul
            '5': (0, 0, 255),      # Azul oscuro
            '6': (25, 25, 112)     # Azul marino
        }
        
        # Inicializar ventana
        self.screen = pygame.display.set_mode((self.WINDOW_SIZE, self.WINDOW_SIZE + self.INFO_HEIGHT))
        pygame.display.set_caption('Juego de Matrices')
        self.font = pygame.font.Font(None, 36)
        
    def dibujar_celda(self, i, j, color, numero=None):
        x = self.MARGIN + j * (self.CELL_SIZE + self.MARGIN)
        y = self.MARGIN + i * (self.CELL_SIZE + self.MARGIN)
        
        # Dibujar rectángulo
        pygame.draw.rect(self.screen, color, (x, y, self.CELL_SIZE, self.CELL_SIZE))
        
        # Dibujar número si existe
        if numero and numero != ' ':
            text = self.font.render(str(numero), True, self.COLORS['text'])
            text_rect = text.get_rect(center=(x + self.CELL_SIZE//2, y + self.CELL_SIZE//2))
            self.screen.blit(text, text_rect)
    
    def dibujar_info(self):
        # Dibujar información del juego
        y_pos = self.WINDOW_SIZE + 10
        
        # Número disponible
        texto_numero = f"Número disponible: {self.nuevo_numero}"
        superficie_numero = self.font.render(texto_numero, True, self.COLORS['text'])
        self.screen.blit(superficie_numero, (10, y_pos))
        
        # Combo
        texto_combo = f"Combo: x{self.combo}"
        superficie_combo = self.font.render(texto_combo, True, self.COLORS['text'])
        self.screen.blit(superficie_combo, (10, y_pos + 30))
        
        # Puntaje
        texto_puntaje = f"Puntaje: {self.puntaje}"
        superficie_puntaje = self.font.render(texto_puntaje, True, self.COLORS['text'])
        self.screen.blit(superficie_puntaje, (10, y_pos + 60))
    
    def obtener_celda_clickeada(self, pos):
        x, y = pos
        # Verificar si el clic está dentro de la cuadrícula
        if x < self.MARGIN or y < self.MARGIN:
            return None
            
        # Calcular índices
        col = (x - self.MARGIN) // (self.CELL_SIZE + self.MARGIN)
        row = (y - self.MARGIN) // (self.CELL_SIZE + self.MARGIN)
        
        # Verificar si los índices son válidos
        if 0 <= row < self.GRID_SIZE and 0 <= col < self.GRID_SIZE:
            return (row, col)
        return None
    
    def ejecutar(self, usar_ia=False, delay=1000):
        clock = pygame.time.Clock()
        ai_agent = JuegoAIAgent(self) if usar_ia else None
        last_move_time = 0
        
        while True:
            current_time = pygame.time.get_ticks()
            if usar_ia and current_time - last_move_time >= delay:
                best_move = ai_agent.get_best_move()
                if best_move:
                    self.mover_numero(best_move)
                    last_move_time = current_time
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
                if not usar_ia and event.type == pygame.MOUSEBUTTONDOWN:
                    pos = pygame.mouse.get_pos()
                    celda = self.obtener_celda_clickeada(pos)
                    if celda:
                        self.mover_numero(celda)
            
            self.screen.fill(self.COLORS['background'])
            for i in range(self.GRID_SIZE):
                for j in range(self.GRID_SIZE):
                    valor = self.matriz[i][j]
                    color = self.COLORS.get(valor, self.COLORS['empty'])
                    self.dibujar_celda(i, j, color, valor)
            self.dibujar_info()
            pygame.display.flip()
            clock.tick(60)

def jugar(modo_grafico=False, matriz_inicial=None, numero_disponible=None, usar_ia=False):
    if modo_grafico:
        juego = JuegoMatrizGUI(matriz_inicial, numero_disponible)
        juego.ejecutar(usar_ia=usar_ia)
    else:
        juego = JuegoMatriz(matriz_inicial, numero_disponible)
        while True:
            juego.mostrar_matriz()
            if usar_ia:
                ai_agent = JuegoAIAgent(juego)
                best_move = ai_agent.get_best_move()
                print(f"IA elige mover en: {best_move}")
                exito, mensaje = juego.mover_numero(best_move)
                print(mensaje)
            else:
                entrada = input("\nIngrese posición como 'fila,columna' (o 'q' para salir): ")
                if entrada.lower() == 'q':
                    break
                try:
                    i, j = map(int, entrada.split(','))
                    exito, mensaje = juego.mover_numero((i, j))
                    print(mensaje)
                except:
                    print("Entrada inválida")

if __name__ == "__main__":
    # Para jugar en modo consola:
    # jugar(modo_grafico=False)
    
    # Para jugar en modo gráfico:
    jugar(modo_grafico=True, usar_ia=True)
    