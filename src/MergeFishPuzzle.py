from copy import deepcopy
from typing import List, Tuple, Set

class MergeFishPuzzle:
    def __init__(self, matrix: List[List[int]], next_number: int):
        self.matrix = matrix
        self.next_number = next_number
        self.size = len(matrix)
        self.inner_start = 1
        self.inner_end = self.size - 2

    def get_border_positions(self) -> List[Tuple[int, int]]:
        """Obtiene las posiciones del borde que contienen números."""
        positions = []
        for i in range(self.size):
            for j in range(self.size):
                if i in (0, self.size-1) or j in (0, self.size-1):
                    if self.matrix[i][j] != 0:
                        positions.append((i, j))
        return positions

    def is_valid_move(self, pos: Tuple[int, int]) -> bool:
        """Verifica si un movimiento es válido (hay espacio en la fila/columna)."""
        row, col = pos
        if row in (0, self.size-1):  # Movimiento vertical
            inner_col = [self.matrix[i][col] for i in range(self.inner_start, self.inner_end)]
            return 0 in inner_col
        else:  # Movimiento horizontal
            inner_row = self.matrix[row][self.inner_start:self.inner_end]
            return 0 in inner_row

    def make_move(self, pos: Tuple[int, int]) -> List[List[int]]:
        """Realiza un movimiento y retorna la nueva matriz."""
        new_matrix = deepcopy(self.matrix)
        row, col = pos
        value = new_matrix[row][col]
        
        if row in (0, self.size-1):  # Movimiento vertical
            direction = 1 if row == 0 else -1
            current_row = row
            while current_row + direction in range(self.inner_start, self.inner_end):
                if new_matrix[current_row + direction][col] == 0:
                    new_matrix[current_row + direction][col] = value
                    new_matrix[current_row][col] = self.next_number if current_row == row else 0
                    current_row += direction
                else:
                    break
        else:  # Movimiento horizontal
            direction = 1 if col == 0 else -1
            current_col = col
            while current_col + direction in range(self.inner_start, self.inner_end):
                if new_matrix[row][current_col + direction] == 0:
                    new_matrix[row][current_col + direction] = value
                    new_matrix[row][current_col] = self.next_number if current_col == col else 0
                    current_col += direction
                else:
                    break
        
        return new_matrix

    def find_connections(self, matrix: List[List[int]]) -> Set[Tuple[int, int, int]]:
        """Encuentra todas las conexiones en la matriz."""
        connections = set()
        # Buscar conexiones horizontales
        for i in range(self.size):
            for j in range(self.size - 2):
                if matrix[i][j] == matrix[i][j+1] == matrix[i][j+2] != 0:
                    connections.add((i, j, matrix[i][j]))
                    connections.add((i, j+1, matrix[i][j]))
                    connections.add((i, j+2, matrix[i][j]))

        # Buscar conexiones verticales
        for i in range(self.size - 2):
            for j in range(self.size):
                if matrix[i][j] == matrix[i+1][j] == matrix[i+2][j] != 0:
                    connections.add((i, j, matrix[i][j]))
                    connections.add((i+1, j, matrix[i][j]))
                    connections.add((i+2, j, matrix[i][j]))

        return connections

    def calculate_score(self, connections: Set[Tuple[int, int, int]], bonus: int = 1) -> int:
        """Calcula el puntaje basado en las conexiones."""
        if not connections:
            return 0
        # Agrupar conexiones por número
        number_counts = {}
        for _, _, num in connections:
            number_counts[num] = number_counts.get(num, 0) + 1
        
        # Calcular puntaje total
        total_score = sum(count * num * bonus for num, count in number_counts.items())
        return total_score

    def find_best_move(self) -> Tuple[int, int]:
        """Encuentra el mejor movimiento posible y su puntaje."""
        best_score = 0
        best_move = None
        
        for pos in self.get_border_positions():
            if self.is_valid_move(pos):
                new_matrix = self.make_move(pos)
                connections = self.find_connections(new_matrix)
                score = self.calculate_score(connections)
                
                if score > best_score:
                    best_score = score
                    best_move = pos
        
        return best_move
