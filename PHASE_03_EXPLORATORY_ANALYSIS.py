"""
PHASE 3: EXPLORATORY DATA ANALYSIS

Purpose:
    Comprehensive visual and statistical exploration of engineered features

Input:
    data/processed/f1_first_lap_2022_2024_processed.csv

Output:
    figures/ directory with 10+ visualizations
    Correlation analysis
    Distribution analysis
    Relationship identification

Time: 10-15 minutes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

print("=" * 80)
print("PHASE 3: EXPLORATORY DATA ANALYSIS")
print("=" * 80)
print(f"\nStarted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# Load processed data
input_file = 'data/processed/f1_first_lap_2022_2024_processed.csv'
df = pd.read_csv(input_file)

print(f"\nLoaded data from: {input_file}")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

# Create figures directory
fig_dir = Path('figures')
fig_dir.mkdir(parents=True, exist_ok=True)
print(f"Figures will be saved to: {fig_dir.absolute()}")

# ============================================================================
# 1. TARGET VARIABLE DISTRIBUTION
# ============================================================================

print("\n" + "=" * 80)
print("1. TARGET VARIABLE DISTRIBUTION")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# first_lap_gain histogram
axes[0, 0].hist(df['first_lap_gain'].dropna(), bins=30, edgecolor='black', alpha=0.7)
axes[0, 0].axvline(0, color='red', linestyle='--', linewidth=2, label='No change')
axes[0, 0].set_xlabel('First Lap Position Gain')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title(f'Distribution of Lap 1 Position Changes\nMean: {df["first_lap_gain"].mean():+.2f}, Std: {df["first_lap_gain"].std():.2f}')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# first_lap_success pie chart
success_counts = df['first_lap_success'].value_counts()
colors = ['#2ecc71', '#e74c3c']
axes[0, 1].pie(success_counts, labels=['Success (Gained)', 'Failure (Lost/Same)'], 
               autopct='%1.1f%%', colors=colors, startangle=90)
axes[0, 1].set_title(f'Lap 1 Success Rate\n({success_counts[1.0]:.0f} / {success_counts.sum():.0f} drivers gained positions)')

# Position gain by grid position
grid_groups = df.groupby('grid_position')['first_lap_gain'].mean().reset_index()
axes[1, 0].bar(grid_groups['grid_position'], grid_groups['first_lap_gain'], alpha=0.7)
axes[1, 0].axhline(0, color='red', linestyle='--', linewidth=2)
axes[1, 0].set_xlabel('Grid Position')
axes[1, 0].set_ylabel('Mean Position Gain')
axes[1, 0].set_title('Average Lap 1 Gain by Starting Position')
axes[1, 0].grid(alpha=0.3)

# Box plot by position category
cat_order = ['Front Row', 'Front Runners', 'Midfield', 'Backmarkers']
valid_data = df[df['position_category'].isin(cat_order)]
axes[1, 1].boxplot([valid_data[valid_data['position_category'] == cat]['first_lap_gain'].dropna() 
                      for cat in cat_order], labels=cat_order)
axes[1, 1].axhline(0, color='red', linestyle='--', linewidth=2)
axes[1, 1].set_ylabel('Position Gain')
axes[1, 1].set_title('Position Gain Distribution by Starting Category')
axes[1, 1].tick_params(axis='x', rotation=45)
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(fig_dir / '01_target_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nTarget variable statistics:")
print(f"  Mean gain: {df['first_lap_gain'].mean():+.3f} positions")
print(f"  Median: {df['first_lap_gain'].median():+.0f}")
print(f"  Success rate: {df['first_lap_success'].mean()*100:.1f}%")
print(f"  Saved: 01_target_distribution.png")

# ============================================================================
# 2. CORRELATION MATRIX
# ============================================================================

print("\n" + "=" * 80)
print("2. CORRELATION ANALYSIS")
print("=" * 80)

# Select numeric features for correlation
numeric_features = [
    'grid_position', 'first_lap_gain', 'first_lap_success',
    'chaos_score', 'lap1_position_variance', 'incident_severity',
    'lap1_collision_count', 'weather_index', 'temp_difference',
    'tire_advantage', 'is_tire_outlier', 'is_street_circuit',
    'lap1_dnf', 'race_dnf', 'had_lap1_incident',
    'is_front_row', 'is_front_runner', 'is_midfield', 'is_backmarker'
]

# Filter to existing columns
numeric_features = [f for f in numeric_features if f in df.columns]

# Compute correlations with target
correlations = df[numeric_features].corrwith(df['first_lap_gain']).sort_values(ascending=False)

print("\nTop 10 correlations with first_lap_gain:")
for i, (feat, corr) in enumerate(correlations.head(10).items(), 1):
    variance_explained = corr**2 * 100
    print(f"  {i:2d}. {feat:30s}: {corr:+.3f} ({variance_explained:4.1f}% variance)")

# Correlation heatmap (top features)
top_features = correlations.abs().nlargest(15).index.tolist()
if 'first_lap_gain' not in top_features:
    top_features.append('first_lap_gain')

fig, ax = plt.subplots(figsize=(12, 10))
corr_matrix = df[top_features].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, cbar_kws={'shrink': 0.8}, ax=ax,
            vmin=-0.5, vmax=0.5)
ax.set_title('Correlation Matrix - Top 15 Features', fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(fig_dir / '02_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"\nSaved: 02_correlation_matrix.png")

# ============================================================================
# 3. GRID POSITION EFFECT
# ============================================================================

print("\n" + "=" * 80)
print("3. GRID POSITION EFFECT ANALYSIS")
print("=" * 80)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Success rate by grid position
grid_success = df.groupby('grid_position').agg({
    'first_lap_success': 'mean',
    'driver': 'count'
}).reset_index()
grid_success.columns = ['grid_position', 'success_rate', 'count']

axes[0].bar(grid_success['grid_position'], grid_success['success_rate'] * 100, alpha=0.7)
axes[0].set_xlabel('Grid Position')
axes[0].set_ylabel('Success Rate (%)')
axes[0].set_title('Lap 1 Success Rate by Starting Position')
axes[0].grid(alpha=0.3, axis='y')

# By category
cat_success = df.groupby('position_category')['first_lap_success'].mean() * 100
cat_order = ['Front Row', 'Front Runners', 'Midfield', 'Backmarkers']
cat_success = cat_success.reindex(cat_order)

axes[1].bar(range(len(cat_success)), cat_success, alpha=0.7, color=['#e74c3c', '#f39c12', '#3498db', '#2ecc71'])
axes[1].set_xticks(range(len(cat_success)))
axes[1].set_xticklabels(cat_success.index, rotation=0)
axes[1].set_ylabel('Success Rate (%)')
axes[1].set_title('Success Rate by Position Category')
axes[1].grid(alpha=0.3, axis='y')

for i, v in enumerate(cat_success):
    axes[1].text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(fig_dir / '03_grid_position_effect.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nGrid position correlation:")
print(f"  Pearson r: {df['grid_position'].corr(df['first_lap_gain']):.3f}")
print(f"  Variance explained: {(df['grid_position'].corr(df['first_lap_gain'])**2)*100:.1f}%")

print("\nSuccess rates by category:")
for cat in cat_order:
    rate = cat_success[cat]
    print(f"  {cat:20s}: {rate:5.1f}%")

print(f"\nSaved: 03_grid_position_effect.png")

# ============================================================================
# 4. CHAOS AND INCIDENTS
# ============================================================================

print("\n" + "=" * 80)
print("4. CHAOS AND INCIDENT ANALYSIS")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Chaos score vs position gain
axes[0, 0].scatter(df['chaos_score'], df['first_lap_gain'], alpha=0.3)
axes[0, 0].set_xlabel('Race Chaos Score')
axes[0, 0].set_ylabel('Position Gain')
axes[0, 0].set_title(f'Chaos vs Position Gain (r={df["chaos_score"].corr(df["first_lap_gain"]):.3f})')
axes[0, 0].grid(alpha=0.3)
axes[0, 0].axhline(0, color='red', linestyle='--', alpha=0.5)

# Incident severity distribution
severity_data = df.groupby('incident_severity')['driver'].count()
severity_labels = ['None', 'Minor', 'Moderate', 'Major']
axes[0, 1].bar(severity_data.index, severity_data.values, alpha=0.7, 
               color=['green', 'yellow', 'orange', 'red'])
axes[0, 1].set_xlabel('Incident Severity')
axes[0, 1].set_ylabel('Number of Drivers')
axes[0, 1].set_title('Incident Severity Distribution')
axes[0, 1].set_xticks(severity_data.index)
axes[0, 1].set_xticklabels([severity_labels[i] if i < len(severity_labels) else f'Level {i}' 
                             for i in severity_data.index])
axes[0, 1].grid(alpha=0.3, axis='y')

# Position variance vs success rate
race_stats = df.groupby(['year', 'round']).agg({
    'lap1_position_variance': 'first',
    'first_lap_success': 'mean'
}).reset_index()
axes[1, 0].scatter(race_stats['lap1_position_variance'], race_stats['first_lap_success'] * 100, alpha=0.6)
axes[1, 0].set_xlabel('Lap 1 Position Variance (Race Level)')
axes[1, 0].set_ylabel('Success Rate (%)')
axes[1, 0].set_title('Race Chaos (Variance) vs Success Rate')
axes[1, 0].grid(alpha=0.3)

# Gain by incident presence
incident_gain = df.groupby('had_lap1_incident')['first_lap_gain'].mean()
axes[1, 1].bar(['No Incident', 'Had Incident'], incident_gain.values, alpha=0.7, color=['green', 'red'])
axes[1, 1].set_ylabel('Mean Position Gain')
axes[1, 1].set_title('Position Gain by Incident Presence')
axes[1, 1].axhline(0, color='black', linestyle='--', alpha=0.5)
axes[1, 1].grid(alpha=0.3, axis='y')

for i, v in enumerate(incident_gain.values):
    axes[1, 1].text(i, v + 0.05, f'{v:+.2f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(fig_dir / '04_chaos_incidents.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nChaos metrics:")
print(f"  Chaos score correlation: {df['chaos_score'].corr(df['first_lap_gain']):.3f}")
print(f"  Position variance correlation: {df['lap1_position_variance'].corr(df['first_lap_gain']):.3f}")
print(f"\nIncident analysis:")
print(f"  Drivers with incidents: {df['had_lap1_incident'].sum()} ({df['had_lap1_incident'].mean()*100:.1f}%)")
print(f"  Mean gain (no incident): {df[df['had_lap1_incident']==0]['first_lap_gain'].mean():+.2f}")
print(f"  Mean gain (with incident): {df[df['had_lap1_incident']==1]['first_lap_gain'].mean():+.2f}")

print(f"\nSaved: 04_chaos_incidents.png")

# ============================================================================
# 5. STREET CIRCUIT EFFECT
# ============================================================================

print("\n" + "=" * 80)
print("5. STREET CIRCUIT ANALYSIS")
print("=" * 80)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Success rate comparison
circuit_success = df.groupby('is_street_circuit')['first_lap_success'].mean() * 100
labels = ['Purpose-Built', 'Street Circuit']
colors = ['#3498db', '#e74c3c']

axes[0].bar(labels, circuit_success.values, alpha=0.7, color=colors)
axes[0].set_ylabel('Success Rate (%)')
axes[0].set_title('Lap 1 Success Rate by Circuit Type')
axes[0].grid(alpha=0.3, axis='y')

for i, v in enumerate(circuit_success.values):
    axes[0].text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')

# Difference annotation
diff = circuit_success.values[0] - circuit_success.values[1]
axes[0].annotate(f'Difference: {diff:+.1f}pp', xy=(0.5, max(circuit_success.values) + 3),
                ha='center', fontsize=12, fontweight='bold', color='darkblue')

# Mean position gain
circuit_gain = df.groupby('is_street_circuit')['first_lap_gain'].mean()
axes[1].bar(labels, circuit_gain.values, alpha=0.7, color=colors)
axes[1].set_ylabel('Mean Position Gain')
axes[1].set_title('Mean Lap 1 Position Change by Circuit Type')
axes[1].axhline(0, color='black', linestyle='--', alpha=0.5)
axes[1].grid(alpha=0.3, axis='y')

for i, v in enumerate(circuit_gain.values):
    axes[1].text(i, v + 0.02, f'{v:+.2f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(fig_dir / '05_street_circuit_effect.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nStreet circuit effect:")
print(f"  Purpose-built success rate: {circuit_success.values[0]:.1f}%")
print(f"  Street circuit success rate: {circuit_success.values[1]:.1f}%")
print(f"  Difference: {diff:+.1f} percentage points")
print(f"\nMean position gain:")
print(f"  Purpose-built: {circuit_gain.values[0]:+.2f}")
print(f"  Street circuits: {circuit_gain.values[1]:+.2f}")

print(f"\nSaved: 05_street_circuit_effect.png")

# ============================================================================
# 6. WEATHER EFFECTS
# ============================================================================

print("\n" + "=" * 80)
print("6. WEATHER EFFECTS ANALYSIS")
print("=" * 80)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Success rate by weather condition
weather_success = df.groupby('weather_condition')['first_lap_success'].agg(['mean', 'count']).reset_index()
weather_success.columns = ['condition', 'success_rate', 'count']
weather_order = ['dry', 'damp', 'wet_active']
weather_success = weather_success.set_index('condition').reindex(weather_order).reset_index()

axes[0].bar(range(len(weather_success)), weather_success['success_rate'] * 100, alpha=0.7,
           color=['#f39c12', '#3498db', '#34495e'])
axes[0].set_xticks(range(len(weather_success)))
axes[0].set_xticklabels(['Dry', 'Damp', 'Wet'], rotation=0)
axes[0].set_ylabel('Success Rate (%)')
axes[0].set_title('Lap 1 Success Rate by Weather Condition')
axes[0].grid(alpha=0.3, axis='y')

for i, row in weather_success.iterrows():
    axes[0].text(i, row['success_rate'] * 100 + 2, 
                f"{row['success_rate']*100:.1f}%\n(n={row['count']:.0f})", 
                ha='center', fontsize=9)

# Variance by weather
weather_variance = df.groupby(['year', 'round', 'weather_condition'])['first_lap_gain'].std().reset_index()
weather_variance.columns = ['year', 'round', 'condition', 'variance']
weather_var_summary = weather_variance.groupby('condition')['variance'].mean().reindex(weather_order)

axes[1].bar(range(len(weather_var_summary)), weather_var_summary.values, alpha=0.7,
           color=['#f39c12', '#3498db', '#34495e'])
axes[1].set_xticks(range(len(weather_var_summary)))
axes[1].set_xticklabels(['Dry', 'Damp', 'Wet'], rotation=0)
axes[1].set_ylabel('Position Gain Std Dev')
axes[1].set_title('Lap 1 Variance by Weather (Race-Level)')
axes[1].grid(alpha=0.3, axis='y')

for i, v in enumerate(weather_var_summary.values):
    axes[1].text(i, v + 0.1, f'{v:.2f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(fig_dir / '06_weather_effects.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nWeather effects:")
print(f"  Dry success rate: {weather_success.iloc[0]['success_rate']*100:.1f}%")
print(f"  Damp success rate: {weather_success.iloc[1]['success_rate']*100:.1f}% (n={weather_success.iloc[1]['count']:.0f})")
print(f"  Wet success rate: {weather_success.iloc[2]['success_rate']*100:.1f}%")
print(f"\nVariance (unpredictability):")
print(f"  Dry: {weather_var_summary.values[0]:.2f} std dev")
print(f"  Damp: {weather_var_summary.values[1]:.2f} std dev")
print(f"  Wet: {weather_var_summary.values[2]:.2f} std dev")
print(f"  Wet is {weather_var_summary.values[2]/weather_var_summary.values[0]:.1f}x more variable than dry")

print(f"\nSaved: 06_weather_effects.png")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("EXPLORATORY ANALYSIS COMPLETE")
print("=" * 80)

print(f"\nVisualizations generated: 6")
print(f"Saved to: {fig_dir.absolute()}")
print(f"\nKey findings identified:")
print(f"  1. Grid position effect: r={df['grid_position'].corr(df['first_lap_gain']):.3f}")
print(f"  2. Chaos score effect: r={df['chaos_score'].corr(df['first_lap_gain']):.3f}")
print(f"  3. Street circuit penalty: {diff:.1f}pp")
print(f"  4. Weather variance amplification: {weather_var_summary.values[2]/weather_var_summary.values[0]:.1f}x")
print(f"  5. Success rate range: {cat_success.min():.1f}% to {cat_success.max():.1f}%")

print("\n" + "=" * 80)
print("PHASE 3 COMPLETE")
print("=" * 80)
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"\nNext step: Run Phase 4 (Statistical Testing)")
