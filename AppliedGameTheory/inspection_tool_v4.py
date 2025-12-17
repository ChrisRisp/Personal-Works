import tkinter as tk
import random

# List of first-world countries
first_world_countries = [
    "United States", "Canada", "Germany", "Japan", "Australia",
    "United Kingdom", "France", "Italy", "Spain", "Netherlands",
    "Sweden", "Norway", "Denmark", "Switzerland", "Belgium",
    "Austria", "Finland", "Ireland", "New Zealand", "Singapore"
]

class Agent:
    def __init__(self, agent_id, country_name, alliances):
        self.agent_id = agent_id
        self.country_name = country_name
        self.alliances = alliances
        self.influence = random.randint(1, 100)  # Influence percentage
        self.risk_preference = random.choice(['Low', 'Medium', 'High'])
        self.current_wealth = random.uniform(1000, 10000)
        self.adoption_probability = random.random()

class Model:
    def __init__(self, num_agents):
        self.agents = []
        assigned_countries = random.sample(first_world_countries, num_agents)
        for i in range(num_agents):
            country_name = assigned_countries[i]
            possible_alliances = [c for c in assigned_countries if c != country_name]
            alliances = random.sample(possible_alliances, k=random.randint(1, 3))
            agent = Agent(i, country_name, alliances)
            self.agents.append(agent)

class AgentInspectorApp:
    def __init__(self, master, model):
        self.master = master
        self.model = model
        self.master.title("Agent-State Inspection Tool")
        self.master.configure(bg="#2e2e2e")  # Dark gray background

        # Listbox to select agents
        self.agent_listbox = tk.Listbox(master, width=30, height=15, bg="#3e3e3e", fg="#f0f0f0", selectbackground="#3e3e3e")
        self.agent_listbox.pack(side=tk.LEFT, fill=tk.BOTH, padx=10, pady=10)
        self.agent_listbox.bind('<<ListboxSelect>>', self.display_agent_info)

        # Populate the listbox with agent country names
        for agent in self.model.agents:
            self.agent_listbox.insert(tk.END, f'Agent {agent.agent_id}: {agent.country_name}')

        # Frame to display agent information
        self.info_frame = tk.Frame(master, bg="#3e3e3e")
        self.info_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.info_labels = {
            'Country Name:': tk.Label(self.info_frame, text='Country Name:', bg="#2e2e2e", fg="#f0f0f0", anchor='w'),
            'Risk Preference:': tk.Label(self.info_frame, text='Risk Preference:', bg="#2e2e2e", fg="#f0f0f0", anchor='w'),
            'Current BTC Wealth:': tk.Label(self.info_frame, text='Current BTC Wealth:', bg="#2e2e2e", fg="#f0f0f0", anchor='w'),
            'Adoption Probability:': tk.Label(self.info_frame, text='Adoption Probability:', bg="#2e2e2e", fg="#f0f0f0", anchor='w'),
            'Influence:': tk.Label(self.info_frame, text='Influence:', bg="#2e2e2e", fg="#f0f0f0", anchor='w'),
            'Alliances:': tk.Label(self.info_frame, text='Alliances:', bg="#2e2e2e", fg="#f0f0f0", anchor='w')
        }

        for label in self.info_labels.values():
            label.pack(fill='x', pady=2)

        # Text widget to display alliances
        self.alliances_text = tk.Text(self.info_frame, height=5, bg="#f0f0f0", fg="#000000")
        self.alliances_text.pack(fill='both', pady=2)

    def display_agent_info(self, event):
        selected_index = self.agent_listbox.curselection()
        if selected_index:
            agent = self.model.agents[selected_index[0]]
            self.info_labels['Country Name:'].config(text=f'Country Name: {agent.country_name}')
            self.info_labels['Risk Preference:'].config(text=f'Risk Preference: {agent.risk_preference}')
            self.info_labels['Current BTC Wealth:'].config(text=f'Current BTC Wealth: ${agent.current_wealth:,.2f}')
            self.info_labels['Adoption Probability:'].config(text=f'Adoption Probability: {agent.adoption_probability:.2%}')
            self.info_labels['Influence:'].config(text=f'Influence: {agent.influence}%')
            self.info_labels['Alliances:'].config(text='Alliances:')
            self.alliances_text.delete('1.0', tk.END)
            for idx, alliance in enumerate(agent.alliances, start=1):
                self.alliances_text.insert(tk.END, f"{idx}. {alliance}\n")

# Initialize the model and launch the app
if __name__ == '__main__':
    num_agents = min(10, len(first_world_countries))  # Ensure we don't exceed the number of available country names
    model = Model(num_agents)
    root = tk.Tk()
    app = AgentInspectorApp(root, model)
    root.mainloop()
