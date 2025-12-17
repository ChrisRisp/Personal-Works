import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
from matplotlib.lines import Line2D
import numpy as np

# Adoption data and coordinates from earlier
adoption_data = {
    'USA': 0.7,
    'El Salvador': 0.95,
    'Canada': 0.6,
    'Mexico': 0.65,
    'Brazil': 0.55,
    'Argentina': 0.5,
    'Germany': 0.6,
    'Russia': 0.3,
    'China': 0.1,
    'India': 0.4,
    'Australia': 0.5,
    'South Africa': 0.45,
    'Japan': 0.7,
    'South Korea': 0.6,
    'United Kingdom': 0.65,
    'France': 0.55,
    'Nigeria': 0.6,
    'Kenya': 0.5
}

country_coords = {
    'USA': (-100, 40),
    'El Salvador': (-88.9, 13.7),
    'Canada': (-106.3, 56.1),
    'Mexico': (-102.5, 23.6),
    'Brazil': (-51.9, -14.2),
    'Argentina': (-63.6, -38.4),
    'Germany': (10.4, 51.2),
    'Russia': (100.0, 60.0),
    'China': (104.2, 35.9),
    'India': (78.9, 21.0),
    'Australia': (133.8, -25.3),
    'South Africa': (22.9, -30.6),
    'Japan': (138.2, 36.2),
    'South Korea': (127.8, 36.5),
    'United Kingdom': (-3.4, 55.4),
    'France': (2.2, 46.2),
    'Nigeria': (8.7, 9.1),
    'Kenya': (37.9, 0.0)
}

# Example influence edges (source -> target, weight of influence)
influences = [
    ('El Salvador', 'Mexico', 0.8),
    ('Nigeria', 'Kenya', 0.7),
    ('USA', 'Canada', 0.6),
    ('Germany', 'France', 0.5)
]

fig, ax = plt.subplots(figsize=(14, 10))

m = Basemap(projection='robin', lon_0=0, resolution='c', ax=ax)

m.drawcoastlines()
m.drawcountries()

# Set colormap and normalization
cmap = plt.cm.YlOrRd
norm = plt.Normalize(0, 1)

# Plot countries as circles
for country, (lon, lat) in country_coords.items():
    x, y = m(lon, lat)
    rate = adoption_data.get(country, 0)
    color = cmap(norm(rate))
    m.scatter(x, y, s=200, color=color, edgecolors='k', zorder=5)
    plt.text(x, y, country, fontsize=9, ha='center', va='center', color='white')

# Draw influence arrows
for src, dest, weight in influences:
    lon1, lat1 = country_coords[src]
    lon2, lat2 = country_coords[dest]
    x1, y1 = m(lon1, lat1)
    x2, y2 = m(lon2, lat2)
    
    # Arrow with line width based on influence weight
    ax.annotate("",
                xy=(x2, y2), xycoords='data',
                xytext=(x1, y1), textcoords='data',
                arrowprops=dict(arrowstyle="->",
                                linewidth=weight*4,
                                color='blue',
                                alpha=0.7))

# Colorbar for adoption rate
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

cbar = fig.colorbar(sm, ax=ax, orientation='horizontal', pad=0.05)
cbar.set_label('Bitcoin Adoption Rate')

# ------------------------------------------
# Create custom legend for influence strength
# ------------------------------------------
legend_lines = [
    Line2D([0], [0], color='blue', lw=2, label='Low Influence'),
    Line2D([0], [0], color='blue', lw=4, label='Medium Influence'),
    Line2D([0], [0], color='blue', lw=6, label='High Influence')
]

ax.legend(handles=legend_lines, loc='lower left', title='Influence Strength')

plt.title('Bitcoin Adoption and Influence Between Countries')
plt.show()
