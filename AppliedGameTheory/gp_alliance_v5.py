import tkinter as tk
from tkinter import ttk

class Agent:
    def __init__(self, name):
        self.name = name
        self.influence_on = []      # List of tuples (agent_name, influence_percentage)
        self.influenced_by = []     # List of tuples (agent_name, influence_percentage)

    def add_influence_on(self, agent_name, influence_percentage):
        self.influence_on.append((agent_name, influence_percentage))

    def add_influenced_by(self, agent_name, influence_percentage):
        self.influenced_by.append((agent_name, influence_percentage))

    def normalize_influences(self):
        # Normalize influence_on
        total_influence_on = sum(inf[1] for inf in self.influence_on)
        if total_influence_on > 0:
            self.influence_on = [(inf[0], (inf[1] / total_influence_on) * 100) for inf in self.influence_on]

        # Normalize influenced_by
        total_influenced_by = sum(inf[1] for inf in self.influenced_by)
        if total_influenced_by > 0:
            self.influenced_by = [(inf[0], (inf[1] / total_influenced_by) * 100) for inf in self.influenced_by]

class AllianceInspectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Alliance Inspector")

        # Sample data: Agents and their alliances with raw influence percentages
        self.agents = {
            "United States": Agent("United States"),
            "Germany": Agent("Germany"),
            "France": Agent("France"),
            "United Kingdom": Agent("United Kingdom"),
            "Italy": Agent("Italy"),
            "Canada": Agent("Canada"),
            "Japan": Agent("Japan"),
            "Netherlands": Agent("Netherlands"),
            "Spain": Agent("Spain"),
            "Belgium": Agent("Belgium"),
            "Norway": Agent("Norway"),
            "Denmark": Agent("Denmark")
        }

        # Define raw influence data
        raw_influence_data = {
            "United States": [("Canada", 70), ("United Kingdom", 30)],
            "Germany": [("France", 60), ("Italy", 40)],
            "France": [("Germany", 50), ("Italy", 50)],
            "United Kingdom": [("United States", 80), ("Canada", 20)],
            "Italy": [("Germany", 70), ("France", 30)],
            "Canada": [("United States", 60), ("United Kingdom", 40)],
            "Japan": [("United States", 100)],
            "Netherlands": [("Germany", 50), ("Belgium", 50)],
            "Spain": [("France", 60), ("Italy", 40)],
            "Belgium": [("Netherlands", 70), ("France", 30)],
            "Norway": [("Denmark", 60), ("Sweden", 40)],
            "Denmark": [("Norway", 50), ("Sweden", 50)]
        }

        # Assign raw influences to agents
        for agent_name, influences in raw_influence_data.items():
            for influenced_agent, influence_percentage in influences:
                self.agents[agent_name].add_influence_on(influenced_agent, influence_percentage)
                if influenced_agent in self.agents:
                    self.agents[influenced_agent].add_influenced_by(agent_name, influence_percentage)

        # Normalize influences for all agents
        for agent in self.agents.values():
            agent.normalize_influences()

        # Left frame with listbox
        self.left_frame = tk.Frame(self.root)
        self.left_frame.pack(side=tk.LEFT, padx=10, pady=10)

        self.agent_listbox = tk.Listbox(self.left_frame)
        self.agent_listbox.pack()
        self.agent_listbox.bind("<<ListboxSelect>>", self.on_agent_select)

        for agent_name in self.agents:
            self.agent_listbox.insert(tk.END, agent_name)

        # Right frame with alliance details
        self.right_frame = tk.Frame(self.root)
        self.right_frame.pack(side=tk.RIGHT, padx=10, pady=10)

        self.alliance_label = tk.Label(self.right_frame, text="Alliances:")
        self.alliance_label.pack()

        self.alliance_tree = ttk.Treeview(self.right_frame, columns=("Influence On", "Influenced By"), show="headings")
        self.alliance_tree.heading("Influence On", text="Influence On")
        self.alliance_tree.heading("Influenced By", text="Influenced By")
        self.alliance_tree.pack()

    def on_agent_select(self, event):
        selected_index = self.agent_listbox.curselection()
        if selected_index:
            selected_agent_name = self.agent_listbox.get(selected_index)
            selected_agent = self.agents[selected_agent_name]

            # Clear previous alliances
            for item in self.alliance_tree.get_children():
                self.alliance_tree.delete(item)

            # Determine the maximum number of rows needed
            max_rows = max(len(selected_agent.influence_on), len(selected_agent.influenced_by))

            # Insert new alliances
            for i in range(max_rows):
                influence_on = selected_agent.influence_on[i] if i < len(selected_agent.influence_on) else ("", "")
                influenced_by = selected_agent.influenced_by[i] if i < len(selected_agent.influenced_by) else ("", "")
                self.alliance_tree.insert("", tk.END, values=(f"{influence_on[0]} ({influence_on[1]:.2f}%)", f"{influenced_by[0]} ({influenced_by[1]:.2f}%)"))

if __name__ == "__main__":
    root = tk.Tk()
    app = AllianceInspectorApp(root)
    root.mainloop()
