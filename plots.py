import pickle
import matplotlib.pyplot as plt

with open("opt_fsafc_min_ef/opt_fsafc_min_ef__data.pickle", "rb") as f:
    res = pickle.load(f)

years = list(range(2020, 2101))

for a in ["pal","al","uil"]:
    plt.plot(years, res[a], label=f"{a}")

plt.plot(years, res["pal"]+res["al"]+res["uil"], label="pal+uil+al")

plt.title("Evolution de l'usage des terres (opt fsafc; min ef)")
plt.ylabel("Surface (ha)")
plt.xlabel("Années")
plt.legend()
plt.savefig("land use.png")
