import tkinter as tk
from tkinter import ttk, messagebox
import random

# ==================== ДАТАСЕТ ТА ВИМОГИ ДО ПОЗИЦІЙ ====================
# Характеристики: [Швидкість, Витривалість, Сила, Техніка, Інтелект] (0-100)
POSITIONS = {
    "Вортар":       [40, 50, 60, 80, 85],
    "Захисник":     [65, 80, 90, 60, 75],
    "Півзахисник":  [85, 95, 70, 85, 90],
    "Нападник":     [95, 75, 75, 90, 80],
    "Універсал":    [80, 85, 80, 80, 80]
}

DEFAULT_PLAYERS = [
    {"id": 1,  "name": "Олександр Ш.", "stats": [50, 60, 65, 85, 88]},
    {"id": 2,  "name": "Андрій П.",    "stats": [45, 55, 58, 82, 80]},
    {"id": 3,  "name": "Ілля З.",      "stats": [70, 82, 92, 65, 78]},
    {"id": 4,  "name": "Микола М.",    "stats": [68, 85, 88, 62, 74]},
    {"id": 5,  "name": "Сергій К.",    "stats": [60, 78, 95, 58, 70]},
    {"id": 6,  "name": "Тарас С.",     "stats": [80, 92, 85, 75, 88]},
    {"id": 7,  "name": "Віктор Ц.",    "stats": [88, 80, 68, 92, 85]},
    {"id": 8,  "name": "Михайло М.",   "stats": [98, 78, 70, 89, 79]},
    {"id": 9,  "name": "Артем Д.",     "stats": [85, 72, 94, 78, 82]},
    {"id": 10, "name": "Роман Я.",     "stats": [82, 88, 82, 80, 85]},
    {"id": 11, "name": "Георгій С.",   "stats": [90, 90, 75, 86, 91]},
    {"id": 12, "name": "Денис Б.",     "stats": [35, 45, 55, 75, 70]},
    {"id": 13, "name": "Олег Д.",      "stats": [62, 75, 80, 64, 68]},
    {"id": 14, "name": "Владислав В.", "stats": [88, 70, 72, 85, 76]},
    {"id": 15, "name": "Богдан Л.",    "stats": [75, 82, 78, 82, 83]}
]

# ==================== ГЕНЕТИЧНИЙ АЛГОРИТМ ====================
class TeamGeneticOptimizer:
    def __init__(self, players, positions, pop_size=60, generations=50, mut_rate=0.15, elite_size=4):
        self.players = players
        self.positions = list(positions.keys())
        self.position_requirements = positions
        self.pop_size = pop_size
        self.generations = generations
        self.mut_rate = mut_rate
        self.elite_size = elite_size
        self.num_positions = len(self.positions)

    def calculate_fitness(self, chromosome):
        """Оцінка індивіда: відповідність характеристик гравців вимогам позицій."""
        total_score = 0.0
        for pos_idx, player_id in enumerate(chromosome):
            player = next(p for p in self.players if p["id"] == player_id)
            req_stats = self.position_requirements[self.positions[pos_idx]]
            
            # Схожість за косинусною/евклідовою різницею (максимум 100 балів на позицію)
            diff = sum(abs(p_stat - r_stat) for p_stat, r_stat in zip(player["stats"], req_stats))
            pos_fitness = max(0.0, 100.0 - (diff / len(req_stats)))
            total_score += pos_fitness

        return round(total_score, 2)

    def create_individual(self):
        """Хромосома: унікальні гравці для кожної з 5 позицій."""
        chosen = random.sample(self.players, self.num_positions)
        return [p["id"] for p in chosen]

    def mutate(self, chromosome):
        """Мутація: заміна гравця на випадкового вільного з лави запасних."""
        if random.random() < self.mut_rate:
            pos_to_swap = random.randint(0, self.num_positions - 1)
            bench = [p["id"] for p in self.players if p["id"] not in chromosome]
            if bench:
                chromosome[pos_to_swap] = random.choice(bench)
        return chromosome

    def crossover(self, parent1, parent2):
        """Схрещування з усуненням дублікатів гравців."""
        cut = random.randint(1, self.num_positions - 1)
        child = parent1[:cut]
        for gene in parent2:
            if gene not in child:
                child.append(gene)
            if len(child) == self.num_positions:
                break

        # Якщо довжина не повна через дублікати
        if len(child) < self.num_positions:
            available = [p["id"] for p in self.players if p["id"] not in child]
            child.extend(random.sample(available, self.num_positions - len(child)))
        return child

    def run(self, progress_callback=None):
        population = [self.create_individual() for _ in range(self.pop_size)]
        history_best = []
        history_avg = []
        logs = []

        for gen in range(1, self.generations + 1):
            scored_pop = [(ind, self.calculate_fitness(ind)) for ind in population]
            scored_pop.sort(key=lambda x: x[1], reverse=True)

            best_fitness = scored_pop[0][1]
            avg_fitness = round(sum(s[1] for s in scored_pop) / len(scored_pop), 2)
            history_best.append(best_fitness)
            history_avg.append(avg_fitness)

            log_entry = f"Покоління {gen:02d}: Краща пристосованість = {best_fitness:.2f} | Середня = {avg_fitness:.2f}"
            logs.append(log_entry)

            if progress_callback:
                progress_callback(gen, self.generations, best_fitness, avg_fitness)

            # Елітаризм
            new_population = [scored_pop[i][0] for i in range(self.elite_size)]

            # Селекція рулеткою / турніром та схрещування
            tournament_size = 3
            while len(new_population) < self.pop_size:
                p1 = max(random.sample(scored_pop, tournament_size), key=lambda x: x[1])[0]
                p2 = max(random.sample(scored_pop, tournament_size), key=lambda x: x[1])[0]
                child = self.crossover(p1, p2)
                child = self.mutate(child)
                new_population.append(child)

            population = new_population

        final_scored = [(ind, self.calculate_fitness(ind)) for ind in population]
        final_scored.sort(key=lambda x: x[1], reverse=True)

        # Відбір унікальних рішень
        unique_solutions = []
        seen = set()
        for ind, score in final_scored:
            t = tuple(ind)
            if t not in seen:
                seen.add(t)
                unique_solutions.append((ind, score))

        return unique_solutions, history_best, history_avg, logs

# ==================== ГРАФІЧНИЙ ІНТЕРФЕЙС ====================
class TeamOptimizerGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Оптимізація складу спортивної команди (ГА)")
        self.geometry("1020x720")
        self.minsize(900, 650)
        self.create_widgets()

    def create_widgets(self):
        # Панель налаштувань
        ctrl_frame = ttk.LabelFrame(self, text="Параметри генетичного алгоритму", padding=10)
        ctrl_frame.pack(fill=tk.X, padx=10, pady=5)

        ttk.Label(ctrl_frame, text="Розмір популяції:").grid(row=0, column=0, sticky=tk.W, padx=5)
        self.pop_entry = ttk.Entry(ctrl_frame, width=8)
        self.pop_entry.insert(0, "60")
        self.pop_entry.grid(row=0, column=1, padx=5)

        ttk.Label(ctrl_frame, text="Кількість поколінь:").grid(row=0, column=2, sticky=tk.W, padx=5)
        self.gen_entry = ttk.Entry(ctrl_frame, width=8)
        self.gen_entry.insert(0, "40")
        self.gen_entry.grid(row=0, column=3, padx=5)

        ttk.Label(ctrl_frame, text="Мутація:").grid(row=0, column=4, sticky=tk.W, padx=5)
        self.mut_entry = ttk.Entry(ctrl_frame, width=8)
        self.mut_entry.insert(0, "0.15")
        self.mut_entry.grid(row=0, column=5, padx=5)

        self.btn_run = ttk.Button(ctrl_frame, text="Запустити оптимізацію", command=self.run_algorithm)
        self.btn_run.grid(row=0, column=6, padx=15)

        # Основна робоча область (Вкладки)
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Вкладка 1: Результати (Рівень 1 і 2)
        self.tab_results = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.tab_results, text="Рішення та Склад команди")
        self.setup_results_tab()

        # Вкладка 2: Журналізація процесу (Рівень 2)
        self.tab_logs = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.tab_logs, text="Журнал пошуку (Logs)")
        self.setup_logs_tab()

        # Вкладка 3: Візуалізація збіжності (Рівень 3)
        self.tab_vis = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.tab_vis, text="Візуалізація збіжності")
        self.setup_visualization_tab()

    def setup_results_tab(self):
        self.txt_best = tk.Text(self.tab_results, height=11, font=("Consolas", 10), relief=tk.GROOVE)
        self.txt_best.pack(fill=tk.X, pady=5)

        ttk.Label(self.tab_results, text="Альтернативні менш релевантні рішення (Рівень 2):", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=(10, 2))
        self.txt_alt = tk.Text(self.tab_results, height=14, font=("Consolas", 9), relief=tk.GROOVE)
        self.txt_alt.pack(fill=tk.BOTH, expand=True)

    def setup_logs_tab(self):
        scroll = ttk.Scrollbar(self.tab_logs)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_logs = tk.Text(self.tab_logs, font=("Consolas", 9), yscrollcommand=scroll.set)
        self.txt_logs.pack(fill=tk.BOTH, expand=True)
        scroll.config(command=self.txt_logs.yview)

    def setup_visualization_tab(self):
        self.canvas = tk.Canvas(self.tab_vis, bg="white", highlightthickness=1, highlightbackground="#ccc")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def run_algorithm(self):
        try:
            pop = int(self.pop_entry.get())
            gen = int(self.gen_entry.get())
            mut = float(self.mut_entry.get())
        except ValueError:
            messagebox.showerror("Помилка", "Перевірте коректність введених параметрів!")
            return

        optimizer = TeamGeneticOptimizer(DEFAULT_PLAYERS, POSITIONS, pop, gen, mut)
        solutions, best_hist, avg_hist, logs = optimizer.run()

        self.display_results(solutions)
        self.display_logs(logs)
        self.draw_plot(best_hist, avg_hist)

    def display_results(self, solutions):
        self.txt_best.delete("1.0", tk.END)
        self.txt_alt.delete("1.0", tk.END)

        if not solutions:
            return

        # Найкраще рішення
        best_sol, best_score = solutions[0]
        max_possible = len(POSITIONS) * 100
        p_names = {p["id"]: p["name"] for p in DEFAULT_PLAYERS}

        out_best = [f"=== ОПТИМАЛЬНИЙ СКЛАД КОМАНДИ (Оцінка: {best_score:.2f} / {max_possible}) ==="]
        for pos_idx, p_id in enumerate(best_sol):
            pos_name = list(POSITIONS.keys())[pos_idx]
            out_best.append(f"  * {pos_name:<12} : {p_names[p_id]} (ID: {p_id})")
        self.txt_best.insert(tk.END, "\n".join(out_best))

        # 2-4 альтернативні рішення меншої релевантності
        alternatives = solutions[1:4] if len(solutions) > 3 else solutions[1:]
        out_alt = []
        for rank, (sol, score) in enumerate(alternatives, start=2):
            out_alt.append(f"Варіант #{rank} | Пристосованість: {score:.2f} / {max_possible}")
            for pos_idx, p_id in enumerate(sol):
                pos_name = list(POSITIONS.keys())[pos_idx]
                out_alt.append(f"    - {pos_name:<12} : {p_names[p_id]}")
            out_alt.append("-" * 65)

        self.txt_alt.insert(tk.END, "\n".join(out_alt))

    def display_logs(self, logs):
        self.txt_logs.delete("1.0", tk.END)
        self.txt_logs.insert(tk.END, "\n".join(logs))

    def draw_plot(self, best_hist, avg_hist):
        """Малювання графіку збіжності на Canvas (без сторонніх бібліотек)."""
        self.canvas.delete("all")
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()

        if w < 50 or h < 50:
            w, h = 900, 450

        pad_left, pad_bottom, pad_top, pad_right = 60, 40, 30, 30
        plot_w = w - pad_left - pad_right
        plot_h = h - pad_top - pad_bottom

        # Осі координат
        self.canvas.create_line(pad_left, h - pad_bottom, w - pad_right, h - pad_bottom, width=2)
        self.canvas.create_line(pad_left, h - pad_bottom, pad_left, pad_top, width=2)
        self.canvas.create_text(w // 2, h - 15, text="Покоління", font=("Arial", 9, "bold"))
        self.canvas.create_text(25, h // 2, text="Fitness", angle=90, font=("Arial", 9, "bold"))

        n = len(best_hist)
        if n < 2:
            return

        min_val = min(min(avg_hist), min(best_hist)) - 5
        max_val = max(max(best_hist), 500)
        val_range = max_val - min_val if max_val != min_val else 1.0

        def get_pt(idx, val):
            x = pad_left + (idx / (n - 1)) * plot_w
            y = (h - pad_bottom) - ((val - min_val) / val_range) * plot_h
            return x, y

        # Побудова ліній
        for i in range(n - 1):
            x1, y1 = get_pt(i, best_hist[i])
            x2, y2 = get_pt(i + 1, best_hist[i + 1])
            self.canvas.create_line(x1, y1, x2, y2, fill="#007acc", width=2)

            ax1, ay1 = get_pt(i, avg_hist[i])
            ax2, ay2 = get_pt(i + 1, avg_hist[i + 1])
            self.canvas.create_line(ax1, ay1, ax2, ay2, fill="#e67e22", width=1, dash=(3, 2))

        # Легенда
        self.canvas.create_line(w - 230, 20, w - 190, 20, fill="#007acc", width=2)
        self.canvas.create_text(w - 130, 20, text="Краще значення (Best)", anchor=tk.W)
        self.canvas.create_line(w - 230, 35, w - 190, 35, fill="#e67e22", width=1, dash=(3, 2))
        self.canvas.create_text(w - 130, 35, text="Середнє значення (Avg)", anchor=tk.W)


if __name__ == "__main__":
    app = TeamOptimizerGUI()
    app.mainloop()