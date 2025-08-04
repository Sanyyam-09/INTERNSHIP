import numpy as np
import random
import matplotlib.pyplot as plt

NUM_SPOTS = 10         
ENTRY_POINT = 0        
EPISODES = 5000         
ALPHA = 0.1             
GAMMA = 0.9            
EPSILON = 0.2          

Q_table = np.zeros((NUM_SPOTS, NUM_SPOTS))

def get_reward(slot_chosen, parked_slots):
    if parked_slots[slot_chosen] == 1:
        return -10  # Penalty for choosing an occupied slot
    distance = abs(ENTRY_POINT - slot_chosen)
    return 10 - distance  # Reward closer slots


for episode in range(EPISODES):
    parked_slots = np.zeros(NUM_SPOTS)  # Reset all slots to empty
    state = ENTRY_POINT

    if random.uniform(0, 1) < EPSILON:
        action = np.random.randint(NUM_SPOTS)
    else:
        action = np.argmax(Q_table[state])

    reward = get_reward(action, parked_slots)
    next_state = action

    old_value = Q_table[state, action]
    next_max = np.max(Q_table[next_state])

    Q_table[state, action] = old_value + ALPHA * (reward + GAMMA * next_max - old_value)

print("Final Q-table (each value is expected reward for choosing slot):")
print(np.round(Q_table, 2))

plt.figure(figsize=(10, 4))
plt.bar(np.arange(NUM_SPOTS), Q_table[ENTRY_POINT])
plt.xlabel("Parking Slot")
plt.ylabel("Expected Reward")
plt.title("Optimal Slot Selection (learned by RL)")
plt.grid(True)
plt.show()
