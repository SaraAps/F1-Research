"""
PHASE 4: STATISTICAL TESTING

Purpose:
    Formal hypothesis testing for key research questions

Input:
    data/processed/f1_first_lap_2022_2024_processed.csv

Output:
    Statistical test results with p-values and effect sizes
    Validation of key findings

Research Questions:
    RQ1: Does starting position predict lap 1 outcomes?
    RQ2: Do incidents create asymmetric opportunities?
    RQ3: Does weather enable overtaking?
    RQ4: Do street circuits reduce overtaking?
    RQ5: Is aggressive driving costly?

Time: 5-10 minutes
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

print("=" * 80)
print("PHASE 4: STATISTICAL TESTING")
print("=" * 80)
print(f"\nStarted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# Load processed data
input_file = 'data/processed/f1_first_lap_2022_2024_processed.csv'
df = pd.read_csv(input_file)

print(f"\nLoaded data from: {input_file}")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

# Remove rows with missing target variable
df_valid = df[df['first_lap_gain'].notna()].copy()
print(f"Valid observations (non-null target): {len(df_valid):,}")

# ============================================================================
# RQ1: STARTING POSITION PREDICTS LAP 1 OUTCOMES
# ============================================================================

print("\n" + "=" * 80)
print("RQ1: STARTING POSITION PREDICTS LAP 1 OUTCOMES")
print("=" * 80)

print("\nHypothesis:")
print("  H0: Starting position has no relationship with lap 1 position gain")
print("  H1: Starting position significantly predicts lap 1 position gain")

# Pearson correlation test
r_grid, p_grid = stats.pearsonr(df_valid['grid_position'], df_valid['first_lap_gain'])
variance_explained = r_grid**2

print(f"\nPearson Correlation Test:")
print(f"  Correlation coefficient (r): {r_grid:+.3f}")
print(f"  P-value: {p_grid:.6f}")
print(f"  Variance explained (R²): {variance_explained*100:.2f}%")

if p_grid < 0.001:
    print(f"  Result: HIGHLY SIGNIFICANT (p < 0.001)")
elif p_grid < 0.05:
    print(f"  Result: SIGNIFICANT (p < 0.05)")
else:
    print(f"  Result: NOT SIGNIFICANT (p >= 0.05)")

# Chi-square test for categorical
contingency_table = pd.crosstab(df_valid['position_category'], df_valid['first_lap_success'])
chi2, p_chi, dof, expected = stats.chi2_contingency(contingency_table)

print(f"\nChi-Square Test (position category vs success):")
print(f"  Chi-square statistic: {chi2:.2f}")
print(f"  Degrees of freedom: {dof}")
print(f"  P-value: {p_chi:.6f}")

if p_chi < 0.001:
    print(f"  Result: HIGHLY SIGNIFICANT (p < 0.001)")
elif p_chi < 0.05:
    print(f"  Result: SIGNIFICANT (p < 0.05)")
else:
    print(f"  Result: NOT SIGNIFICANT (p >= 0.05)")

# Effect size (Cramér's V)
n = contingency_table.sum().sum()
cramers_v = np.sqrt(chi2 / (n * (min(contingency_table.shape) - 1)))
print(f"  Effect size (Cramér's V): {cramers_v:.3f}", end="")
if cramers_v > 0.3:
    print(" (LARGE)")
elif cramers_v > 0.1:
    print(" (MEDIUM)")
else:
    print(" (SMALL)")

print("\nSuccess rates by position category:")
for cat in ['Front Row', 'Front Runners', 'Midfield', 'Backmarkers']:
    mask = df_valid['position_category'] == cat
    rate = df_valid[mask]['first_lap_success'].mean() * 100
    n = mask.sum()
    print(f"  {cat:20s}: {rate:5.1f}% (n={n:4d})")

print("\nConclusion:")
if p_grid < 0.001 and p_chi < 0.001:
    print("  Starting position STRONGLY predicts lap 1 outcomes (both tests p<0.001)")
    print(f"  Backmarkers are {df_valid[df_valid['position_category']=='Backmarkers']['first_lap_success'].mean() / df_valid[df_valid['position_category']=='Front Row']['first_lap_success'].mean():.1f}x more likely to gain positions")
else:
    print("  Evidence insufficient to reject null hypothesis")

# ============================================================================
# RQ2: INCIDENTS CREATE ASYMMETRIC OPPORTUNITIES
# ============================================================================

print("\n" + "=" * 80)
print("RQ2: INCIDENTS CREATE ASYMMETRIC OPPORTUNITIES (CHAOS ASYMMETRY)")
print("=" * 80)

print("\nHypothesis:")
print("  H0: Incident severity has no effect on position gain distribution")
print("  H1: Major incidents create skewed gain/loss distribution (more beneficiaries than victims)")

# Correlation with chaos score
r_chaos, p_chaos = stats.pearsonr(df_valid['chaos_score'], df_valid['first_lap_gain'])

print(f"\nChaos Score Correlation:")
print(f"  Correlation coefficient (r): {r_chaos:+.3f}")
print(f"  P-value: {p_chaos:.6f}")
print(f"  Variance explained: {(r_chaos**2)*100:.2f}%")

if p_chaos < 0.001:
    print(f"  Result: HIGHLY SIGNIFICANT (p < 0.001)")
elif p_chaos < 0.05:
    print(f"  Result: SIGNIFICANT (p < 0.05)")
else:
    print(f"  Result: NOT SIGNIFICANT (p >= 0.05)")

# Compare high-chaos vs low-chaos races
df_valid['high_chaos'] = df_valid['chaos_score'] > df_valid['chaos_score'].median()

high_chaos_success = df_valid[df_valid['high_chaos']]['first_lap_success'].mean()
low_chaos_success = df_valid[~df_valid['high_chaos']]['first_lap_success'].mean()

print(f"\nSuccess Rate by Chaos Level:")
print(f"  Low chaos races: {low_chaos_success*100:.1f}%")
print(f"  High chaos races: {high_chaos_success*100:.1f}%")
print(f"  Difference: {(high_chaos_success - low_chaos_success)*100:+.1f}pp")

# T-test
high_chaos_gains = df_valid[df_valid['high_chaos']]['first_lap_gain']
low_chaos_gains = df_valid[~df_valid['high_chaos']]['first_lap_gain']
t_stat, p_ttest = stats.ttest_ind(high_chaos_gains, low_chaos_gains)

print(f"\nTwo-Sample T-Test (mean position gain):")
print(f"  T-statistic: {t_stat:.3f}")
print(f"  P-value: {p_ttest:.6f}")

if p_ttest < 0.001:
    print(f"  Result: HIGHLY SIGNIFICANT (p < 0.001)")
elif p_ttest < 0.05:
    print(f"  Result: SIGNIFICANT (p < 0.05)")
else:
    print(f"  Result: NOT SIGNIFICANT (p >= 0.05)")

# Variance comparison (Levene's test)
stat_var, p_var = stats.levene(high_chaos_gains, low_chaos_gains)

print(f"\nVariance Test (Levene's):")
print(f"  Statistic: {stat_var:.3f}")
print(f"  P-value: {p_var:.6f}")
print(f"  High chaos variance: {high_chaos_gains.var():.2f}")
print(f"  Low chaos variance: {low_chaos_gains.var():.2f}")
print(f"  Variance ratio: {high_chaos_gains.var() / low_chaos_gains.var():.2f}x")

if p_var < 0.05:
    print(f"  Result: SIGNIFICANT difference in variance (p < 0.05)")
else:
    print(f"  Result: NO significant difference in variance")

# Victim vs Beneficiary analysis
severe_incidents = df_valid[df_valid['incident_severity'] >= 2]
victims = severe_incidents[severe_incidents['first_lap_gain'] < -2]
beneficiaries = severe_incidents[severe_incidents['first_lap_gain'] > 2]

print(f"\nAsymmetry Analysis (races with major incidents):")
print(f"  Victims (lost >2 positions): {len(victims)} ({len(victims)/len(severe_incidents)*100:.1f}%)")
print(f"  Beneficiaries (gained >2): {len(beneficiaries)} ({len(beneficiaries)/len(severe_incidents)*100:.1f}%)")
print(f"  Ratio: {len(beneficiaries)/len(victims) if len(victims) > 0 else 0:.1f}:1 (beneficiaries:victims)")

print("\nConclusion:")
if p_chaos < 0.001 and (high_chaos_success - low_chaos_success) > 0:
    print("  Incidents create SIGNIFICANT asymmetric opportunities")
    print("  High-chaos races have more winners than losers")
else:
    print("  Evidence weak for chaos asymmetry hypothesis")

# ============================================================================
# RQ3: WEATHER ENABLES OVERTAKING
# ============================================================================

print("\n" + "=" * 80)
print("RQ3: WEATHER ENABLES OVERTAKING")
print("=" * 80)

print("\nHypothesis:")
print("  H0: Weather conditions have no effect on lap 1 overtaking")
print("  H1: Wet/damp conditions increase lap 1 position changes")

# Chi-square test
weather_contingency = pd.crosstab(df_valid['weather_condition'], df_valid['first_lap_success'])
chi2_weather, p_weather, dof_weather, _ = stats.chi2_contingency(weather_contingency)

print(f"\nChi-Square Test (weather vs success):")
print(f"  Chi-square statistic: {chi2_weather:.2f}")
print(f"  P-value: {p_weather:.6f}")

if p_weather < 0.001:
    print(f"  Result: HIGHLY SIGNIFICANT (p < 0.001)")
elif p_weather < 0.05:
    print(f"  Result: SIGNIFICANT (p < 0.05)")
else:
    print(f"  Result: NOT SIGNIFICANT (p >= 0.05)")

# Success rates
print(f"\nSuccess rates by weather:")
for weather in ['dry', 'damp', 'wet_active']:
    mask = df_valid['weather_condition'] == weather
    if mask.sum() > 0:
        rate = df_valid[mask]['first_lap_success'].mean() * 100
        n = mask.sum()
        print(f"  {weather:15s}: {rate:5.1f}% (n={n:4d})")

# Variance analysis
print(f"\nVariance by weather (position gain):")
for weather in ['dry', 'damp', 'wet_active']:
    mask = df_valid['weather_condition'] == weather
    if mask.sum() > 0:
        variance = df_valid[mask]['first_lap_gain'].var()
        print(f"  {weather:15s}: {variance:.2f}")

# Wet vs Dry comparison
wet_mask = df_valid['weather_condition'].isin(['damp', 'wet_active'])
dry_mask = df_valid['weather_condition'] == 'dry'

if wet_mask.sum() > 0 and dry_mask.sum() > 0:
    wet_success = df_valid[wet_mask]['first_lap_success'].mean()
    dry_success = df_valid[dry_mask]['first_lap_success'].mean()
    
    # Proportion test
    wet_successes = df_valid[wet_mask]['first_lap_success'].sum()
    wet_total = wet_mask.sum()
    dry_successes = df_valid[dry_mask]['first_lap_success'].sum()
    dry_total = dry_mask.sum()
    
    # Z-test for proportions
    p1 = wet_successes / wet_total
    p2 = dry_successes / dry_total
    p_pooled = (wet_successes + dry_successes) / (wet_total + dry_total)
    
    se = np.sqrt(p_pooled * (1 - p_pooled) * (1/wet_total + 1/dry_total))
    z_stat = (p1 - p2) / se
    p_z = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    
    print(f"\nWet/Damp vs Dry Comparison:")
    print(f"  Wet/Damp success: {wet_success*100:.1f}%")
    print(f"  Dry success: {dry_success*100:.1f}%")
    print(f"  Difference: {(wet_success - dry_success)*100:+.1f}pp")
    print(f"  Z-statistic: {z_stat:.3f}")
    print(f"  P-value: {p_z:.6f}")
    
    if p_z < 0.05:
        print(f"  Result: SIGNIFICANT (p < 0.05)")
    else:
        print(f"  Result: NOT SIGNIFICANT")

print("\nConclusion:")
if p_weather < 0.05:
    print("  Weather conditions SIGNIFICANTLY affect lap 1 outcomes")
    if wet_mask.sum() > 0:
        print(f"  Wet/damp conditions show {(wet_success - dry_success)*100:+.1f}pp difference vs dry")
else:
    print("  No significant weather effect detected")

# ============================================================================
# RQ4: STREET CIRCUITS REDUCE OVERTAKING
# ============================================================================

print("\n" + "=" * 80)
print("RQ4: STREET CIRCUITS REDUCE OVERTAKING")
print("=" * 80)

print("\nHypothesis:")
print("  H0: Circuit type has no effect on lap 1 overtaking")
print("  H1: Street circuits have lower lap 1 position change rate")

# Success rate comparison
street_mask = df_valid['is_street_circuit'] == 1
purpose_mask = df_valid['is_street_circuit'] == 0

street_success = df_valid[street_mask]['first_lap_success'].mean()
purpose_success = df_valid[purpose_mask]['first_lap_success'].mean()

print(f"\nSuccess rates:")
print(f"  Street circuits: {street_success*100:.1f}% (n={street_mask.sum()})")
print(f"  Purpose-built: {purpose_success*100:.1f}% (n={purpose_mask.sum()})")
print(f"  Difference: {(purpose_success - street_success)*100:+.1f}pp")

# Proportion test
street_successes = df_valid[street_mask]['first_lap_success'].sum()
street_total = street_mask.sum()
purpose_successes = df_valid[purpose_mask]['first_lap_success'].sum()
purpose_total = purpose_mask.sum()

p1_circuit = street_successes / street_total
p2_circuit = purpose_successes / purpose_total
p_pooled_circuit = (street_successes + purpose_successes) / (street_total + purpose_total)

se_circuit = np.sqrt(p_pooled_circuit * (1 - p_pooled_circuit) * (1/street_total + 1/purpose_total))
z_circuit = (p1_circuit - p2_circuit) / se_circuit
p_circuit = 2 * (1 - stats.norm.cdf(abs(z_circuit)))

print(f"\nTwo-Proportion Z-Test:")
print(f"  Z-statistic: {z_circuit:.3f}")
print(f"  P-value: {p_circuit:.6f}")

if p_circuit < 0.001:
    print(f"  Result: HIGHLY SIGNIFICANT (p < 0.001)")
elif p_circuit < 0.05:
    print(f"  Result: SIGNIFICANT (p < 0.05)")
else:
    print(f"  Result: NOT SIGNIFICANT")

# T-test for mean position gain
t_circuit, p_t_circuit = stats.ttest_ind(
    df_valid[street_mask]['first_lap_gain'],
    df_valid[purpose_mask]['first_lap_gain']
)

print(f"\nT-Test (mean position gain):")
print(f"  Street mean: {df_valid[street_mask]['first_lap_gain'].mean():+.2f}")
print(f"  Purpose mean: {df_valid[purpose_mask]['first_lap_gain'].mean():+.2f}")
print(f"  T-statistic: {t_circuit:.3f}")
print(f"  P-value: {p_t_circuit:.6f}")

if p_t_circuit < 0.05:
    print(f"  Result: SIGNIFICANT (p < 0.05)")
else:
    print(f"  Result: NOT SIGNIFICANT")

# Effect size (Cohen's d)
mean_diff = purpose_success - street_success
pooled_std = np.sqrt(((street_total - 1) * df_valid[street_mask]['first_lap_success'].var() + 
                      (purpose_total - 1) * df_valid[purpose_mask]['first_lap_success'].var()) / 
                     (street_total + purpose_total - 2))
cohens_d = mean_diff / pooled_std

print(f"\nEffect size (Cohen's d): {cohens_d:.3f}", end="")
if abs(cohens_d) > 0.8:
    print(" (LARGE)")
elif abs(cohens_d) > 0.5:
    print(" (MEDIUM)")
elif abs(cohens_d) > 0.2:
    print(" (SMALL)")
else:
    print(" (NEGLIGIBLE)")

print("\nConclusion:")
if p_circuit < 0.05:
    print("  Street circuits SIGNIFICANTLY reduce lap 1 overtaking")
    print(f"  Effect size: {(purpose_success - street_success)*100:.1f}pp disadvantage")
else:
    print("  No significant circuit type effect")

# ============================================================================
# RQ5: AGGRESSIVE DRIVING IS COSTLY
# ============================================================================

print("\n" + "=" * 80)
print("RQ5: AGGRESSIVE DRIVING IS COSTLY")
print("=" * 80)

print("\nHypothesis:")
print("  H0: Large position changes (risk-taking) do not increase DNF rate")
print("  H1: Aggressive drivers (large gains/losses) have higher DNF rate")

# Define aggressive drivers (large absolute position changes)
df_valid['aggressive_driver'] = df_valid['first_lap_gain'].abs() >= 3

aggressive_dnf_rate = df_valid[df_valid['aggressive_driver']]['race_dnf'].mean()
conservative_dnf_rate = df_valid[~df_valid['aggressive_driver']]['race_dnf'].mean()

print(f"\nDNF rates:")
print(f"  Aggressive (|gain| >= 3): {aggressive_dnf_rate*100:.1f}% (n={df_valid['aggressive_driver'].sum()})")
print(f"  Conservative (|gain| < 3): {conservative_dnf_rate*100:.1f}% (n={(~df_valid['aggressive_driver']).sum()})")
print(f"  Risk ratio: {aggressive_dnf_rate / conservative_dnf_rate:.2f}x")

# Chi-square test
aggression_contingency = pd.crosstab(df_valid['aggressive_driver'], df_valid['race_dnf'])
chi2_agg, p_agg, _, _ = stats.chi2_contingency(aggression_contingency)

print(f"\nChi-Square Test:")
print(f"  Chi-square statistic: {chi2_agg:.2f}")
print(f"  P-value: {p_agg:.6f}")

if p_agg < 0.001:
    print(f"  Result: HIGHLY SIGNIFICANT (p < 0.001)")
elif p_agg < 0.05:
    print(f"  Result: SIGNIFICANT (p < 0.05)")
else:
    print(f"  Result: NOT SIGNIFICANT")

# Lap 1 DNF specifically
lap1_aggressive_dnf = df_valid[df_valid['aggressive_driver']]['lap1_dnf'].mean()
lap1_conservative_dnf = df_valid[~df_valid['aggressive_driver']]['lap1_dnf'].mean()

print(f"\nLap 1 DNF rates:")
print(f"  Aggressive: {lap1_aggressive_dnf*100:.1f}%")
print(f"  Conservative: {lap1_conservative_dnf*100:.1f}%")
print(f"  Risk ratio: {lap1_aggressive_dnf / lap1_conservative_dnf if lap1_conservative_dnf > 0 else float('inf'):.2f}x")

print("\nConclusion:")
if p_agg < 0.05:
    print("  Aggressive driving SIGNIFICANTLY increases DNF risk")
    print(f"  Risk multiplier: {aggressive_dnf_rate / conservative_dnf_rate:.1f}x higher DNF rate")
else:
    print("  No significant relationship between aggression and DNF")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("STATISTICAL TESTING SUMMARY")
print("=" * 80)

print("\nResearch Question Results:")
print(f"\n  RQ1 (Grid Position):")
print(f"      Pearson r: {r_grid:+.3f}, p={p_grid:.6f}")
print(f"      Status: {'SIGNIFICANT' if p_grid < 0.001 else 'NOT SIGNIFICANT'}")

print(f"\n  RQ2 (Chaos Asymmetry):")
print(f"      Chaos correlation: {r_chaos:+.3f}, p={p_chaos:.6f}")
print(f"      Variance ratio: {high_chaos_gains.var() / low_chaos_gains.var():.2f}x")
print(f"      Status: {'SIGNIFICANT' if p_chaos < 0.001 else 'NOT SIGNIFICANT'}")

print(f"\n  RQ3 (Weather Effect):")
print(f"      Chi-square: {chi2_weather:.2f}, p={p_weather:.6f}")
if wet_mask.sum() > 0:
    print(f"      Wet advantage: {(wet_success - dry_success)*100:+.1f}pp")
print(f"      Status: {'SIGNIFICANT' if p_weather < 0.05 else 'NOT SIGNIFICANT'}")

print(f"\n  RQ4 (Street Circuits):")
print(f"      Success difference: {(purpose_success - street_success)*100:+.1f}pp")
print(f"      Z-test: p={p_circuit:.6f}")
print(f"      Status: {'SIGNIFICANT' if p_circuit < 0.05 else 'NOT SIGNIFICANT'}")

print(f"\n  RQ5 (Aggressive Driving):")
print(f"      DNF risk ratio: {aggressive_dnf_rate / conservative_dnf_rate:.2f}x")
print(f"      Chi-square: p={p_agg:.6f}")
print(f"      Status: {'SIGNIFICANT' if p_agg < 0.05 else 'NOT SIGNIFICANT'}")

# Count significant findings
significant_count = sum([
    p_grid < 0.001,
    p_chaos < 0.001,
    p_weather < 0.05,
    p_circuit < 0.05,
    p_agg < 0.05
])

print(f"\n\nSignificant findings: {significant_count} / 5")
print(f"Statistical power: {'STRONG' if significant_count >= 4 else 'MODERATE' if significant_count >= 3 else 'WEAK'}")

print("\n" + "=" * 80)
print("PHASE 4 COMPLETE")
print("=" * 80)
print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"\nAll hypothesis tests completed with formal statistical validation.")
print(f"Proceed to modeling (Phase 5) or thesis writing with these validated findings.")
