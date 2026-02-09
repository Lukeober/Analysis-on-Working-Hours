import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
import os
from statsmodels.iolib.summary2 import summary_col


# ============================================================================
# LOAD DATA
# ============================================================================
# Read compressed CSV file (automatically handles .gz decompression)

if os.path.isfile("/Volumes/G/Econometrics/usa_00005.csv.gz"):
    df = pd.read_csv("/Volumes/G/Econometrics/usa_00005.csv.gz", compression='gzip')
else:
    df = pd.read_csv('cleaned_data.csv')
# Alternative: pandas auto-detects .gz extension, so you can also use:
# df = pd.read_csv("D:/Econometrics/usa_00003.csv.gz")

print(f"Original dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

#other useful code to properly display information properly
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', str)



# ============================================================================
# 1. DATA CLEANING
# ============================================================================

# Keep observations where age is between 18 and 65 (inclusive)
df = df[(df['AGE'] >= 18) & (df['AGE'] <= 65)].copy()
print(f"After age filter: {df.shape}")

# Create education level categories
df['EDUC_LEVEL'] = np.nan

conditions = [
    (df['EDUCD'] >= 2) & (df['EDUCD'] <= 61),
    (df['EDUCD'] >= 62) & (df['EDUCD'] <= 64),
    (df['EDUCD'] >= 65) & (df['EDUCD'] <= 80),
    (df['EDUCD'] >= 81) & (df['EDUCD'] <= 100),
    (df['EDUCD'] >= 101) & (df['EDUCD'] <= 110),
    (df['EDUCD'] >= 111) & (df['EDUCD'] <= 116)
]

choices = [1, 2, 3, 4, 5, 6]

df['EDUC_LEVEL'] = np.select(conditions, choices, default=np.nan)

# Create education dummy variables (k-1 dummies, omitting category 1 as reference)
df['EDUC_HS'] = (df['EDUC_LEVEL'] == 2).astype(int)
df['EDUC_SOMECOLL'] = (df['EDUC_LEVEL'] == 3).astype(int)
df['EDUC_ASSOC'] = (df['EDUC_LEVEL'] == 4).astype(int)
df['EDUC_BACH'] = (df['EDUC_LEVEL'] == 5).astype(int)
df['EDUC_GRAD'] = (df['EDUC_LEVEL'] == 6).astype(int)

# Create graduate indicator (those with bachelor's or higher)
df['GRAD'] = np.where(df['EDUCD'] >= 81, df['EDUCD'], np.nan)

print("\nEducation level distribution:")
print(df['EDUC_LEVEL'].value_counts().sort_index())

# Create AGE level categories
df['ENROLLMENT'] = np.nan

conditions = [
    (df['SCHLTYPE'] == 0),
    (df['SCHLTYPE'] >= 1)
]

choices = [1, 2]

df['ENROLLMENT'] = np.select(conditions, choices, default=np.nan)

# Create age dummy variables (k-1 dummies, omitting category 1 as reference)
df['INSCHOOL'] = (df['ENROLLMENT'] == 2).astype(int)



print("\nSchool type distrobution distribution:")
print(df['ENROLLMENT'].value_counts().sort_index())

print("\n")
#make sure that race can be numbered and organized to a name and not just a number
race_label = {
    1: 'White',
    2: 'Black/African American',
    3: 'American Indian/Alaska Native',
    4: 'Chinese',
    5: 'Japanese',
    6: 'Other Asian/Pacific Islander',
    7: 'Other race, nec',
    8: 'Two major races',
    9: 'Three/more major races'
}

sex_label ={
    1: 'Male',
    2: 'Female'
}

region_label ={
    11: 'New England Division',
    12: 'Middle Atlantic Division',
    13: 'Mixed Northeast Divisions',
    21: 'East North Central Division',
    22: 'West North Central Division',
    23: 'Mixed Midwestern Divisions',
    31: 'South Atlantic Division',
    32: 'East South Central Division',
    33: 'West South Central Division',
    34:	'Mixed Southern Divisions',
    41:	'Mountain Division',
    42:	'Pacific Division',
    43:	'Mixed Western Divisions',
    91: 'Overseas Military/Military Installations',
    92: 'PUMA boundaries cross state lines - Metro sample',
    97: 'State not identified',
    99: 'Not identified'
}
marst_label ={
    1: 'Married-spouse present',
    2: 'Married-spouse absent',
    3: 'Separated',
    4: 'Divorced',
    5: 'Widowed',
    6: 'Never married/single',
    9: 'Blank, missing'
}

metro_label ={
    0: 'Metropolitan status indeterminable (mixed)',
    1: 'Not in metropolitan area',
    2: 'In central/principal city',
    3: 'Not in central/principal city but in city',
    4: 'Central/principal city status indeterminable (mixed)'
}
#schltype_label ={}

# ============================================================================
# 2. DESCRIPTIVE STATISTICS BY Gender and if they have children
# ============================================================================

print("\n" + "="*60)
print("DESCRIPTIVE STATISTICS: HOURS WORKED BY GENDER")
print("="*60)


# Male statistics (assuming sex == 1 is male)
print("\nMALE (SEX == 1):")
male_hours = df[df['SEX'] == 1] ['UHRSWORK']
print(male_hours.describe())
print(f"Median: {male_hours.median()} That are between the ages of 18 and 65")

# Female statistics (assuming sex == 2 is female)
print("\nFEMALE (SEX == 2):")
female_hours = df[df['SEX'] == 2]['UHRSWORK']
print(female_hours.describe())
print(f"Median: {female_hours.median()} That are between the ages of 18 and 65")

print("\nINTERPRETATION:")
print(f"Male mean: {male_hours.mean():.2f} hours/week")
print(f"Female mean: {female_hours.mean():.3f} hours/week")
print(f"Difference: {male_hours.mean() - female_hours.mean():.3f} hours/week")
print(f"Male std: {male_hours.std():.3f}")
print(f"Female std: {female_hours.std():.3f}")
print("\n\n\n")




#This is the averge for Male and Female that have children
#Male Statistics assuming sex==1 and is a father
# Female statistics (assuming sex == 2 is female and is a mother)
print("\nMALE (SEX == 1) and has at least 1 child:")
father_hours = df[(df['SEX'] ==1) & (df['NCHILD'] > 0) ] ['UHRSWORK']
print(father_hours.describe())
print(f"Median: {father_hours.median()} That are between fathers the ages of 18 and 65")
print("\nFemale (SEX== 2) and has at least 1 child:")
mother_hours = df[(df['SEX'] == 2) & (df['NCHILD'] > 0) ] ['UHRSWORK']
print(mother_hours.describe())
print(f"Median: {mother_hours.median()} That are between mothers the ages of 18 and 65")

print("\nINTERPRETATION of Mother and Fathers:")
print(f"Father mean: {father_hours.mean():.3f} hours/week")
print(f"Mother mean: {mother_hours.mean():.3f} hours/week")
print(f"Difference: {father_hours.mean() - mother_hours.mean():.3f} hours/week")
print(f"Father std: {father_hours.std():.3f}")
print(f"Mother std: {mother_hours.std():.3f}")


col_check =[
    "SEX", "AGE", "RACE", "UHRSWORK", "REGION", "MARST", 'NCHILD', "SCHLTYPE", "ENROLLMENT",
    "METRO", "EDUC_HS", "EDUC_SOMECOLL", "EDUC_ASSOC", "EDUC_BACH",
    "EDUC_GRAD", "EDUC_GRAD", "EDUC_LEVEL",
]
summ_table = df[col_check].agg(["count", "min", "max", "median", "mean", "std"])

print("\n")
print(summ_table.round(2))
print("\n")

nice_table = summ_table.T.round(2)
nice_table.to_excel("Summary_Statistics.xlsx", index=True)
print("File successfully saved as 'Summary_Statistics.xlsx'")
print("\n")

#================================================================================
#3. code books for the variabels and what they mea
# and effects between them
#================================================================================
print("--- Race Codebook ---")
for code, name in race_label.items():
    print(f"{code} = {name}")

print('\n')
print("--- Sex Codebook ---")
for code, name in sex_label.items():
    print(f"{code} = {name}")

print('\n')
print("---  Region Codebook ---")
for code, name in region_label.items():
    print(f"{code} = {name}")

print('\n')
print("--- MARST Codebook ---")
for code, name in marst_label.items():
    print(f"{code} = {name}")

print('\n')

# ============================================================================
# 4. REGRESSION MODELS
# ============================================================================

# Convert categorical variables to category type for proper dummy creation
categorical_vars = ['SEX', 'YEAR', 'REGION', 'MARST', 'EDUC_LEVEL', 'SCHLTYPE', 'METRO']
for var in categorical_vars:
    if var in df.columns:
        df[var] = df[var].astype('category')

print("\n" + "="*60)
print("REGRESSION ANALYSIS")
print("="*60)

#========================================================
# Model 1: Basic model with categorical education levels
#========================================================
print("\n--- MODEL 1: With categorical education levels ---")
formula1 = ('UHRSWORK ~ AGE + C(SEX) +C(RACE)+ C(YEAR) + C(REGION) + C(MARST) + C(EDUC_LEVEL) '
            '+ C(SCHLTYPE) + C(METRO)')

# Drop rows with missing values for the regression
model_vars = ['UHRSWORK', 'AGE', 'SEX', 'RACE', 'YEAR', 'REGION', 'MARST', 'EDUC_LEVEL', 'SCHLTYPE', 'METRO']
df_reg = df[model_vars].dropna()

model1 = smf.ols(formula=formula1, data=df_reg).fit(cov_type='HC3')  # Robust standard errors
print(model1.summary())
output = summary_col([model1], stars=True, float_format='%0.2f',
                     info_dict={'N':lambda x: "{0:d}".format(int(x.nobs)),
                                'R2':lambda x: "{:.2f}".format(x.rsquared)})


#=================================
# Model 2: With education dummies
#=================================
print("\n--- MODEL 2: With education dummy variables ---")
formula2 = ('UHRSWORK ~ AGE + C(SEX) + C(RACE) + C(YEAR) + C(REGION) + C(MARST) + EDUC_HS '
            ' + EDUC_SOMECOLL + EDUC_ASSOC + EDUC_BACH + EDUC_GRAD + C(METRO)')

model_vars2 = ['UHRSWORK', 'AGE', 'SEX', 'RACE', 'YEAR', 'REGION', 'MARST', 'EDUC_HS',
               'EDUC_SOMECOLL', 'EDUC_ASSOC', 'EDUC_BACH', 'EDUC_GRAD',  'METRO']
df_reg2 = df[model_vars2].dropna()

model2 = smf.ols(formula=formula2, data=df_reg2).fit(cov_type='HC3')
print(model2.summary())

output_2 = summary_col([model2], stars=True, float_format='%0.2f',
                     info_dict={'N':lambda x: "{0:d}".format(int(x.nobs)),
                                'R2':lambda x: "{:.2f}".format(x.rsquared)})


# ============================================================================
# 5. ADDITIONAL ANALYSIS
# ============================================================================

print("\n" + "="*60)
print("SUGGESTED ADDITIONAL ANALYSES")
print("="*60)

# Gender-education interaction
print("\n--- MODEL 3: Gender × Education Interaction ---")
formula3 = ('UHRSWORK ~ AGE + C(SEX) * C(EDUC_LEVEL) + C(YEAR) + C(REGION) + C(MARST) '
            '+ C(SCHLTYPE) + INSCHOOL + C(METRO)')


try:
    model3 = smf.ols(formula=formula3, data=df_reg).fit(cov_type='HC3')
    print(model3.summary())

    output_3 = summary_col([model3], stars=True, float_format='%0.2f',
                         info_dict={'N': lambda x: "{0:d}".format(int(x.nobs)),
                                    'R2': lambda x: "{:.2f}".format(x.rsquared)})
except:
    print("Could not estimate interaction model - check for sufficient variation")

# Subsample analysis: Full-time workers only (e.g., >= 35 hours)
print("\n--- MODEL 4: Full-time workers only (UHRSWORK >= 35) ---")
df_fulltime = df_reg[df_reg['UHRSWORK'] >= 35]
try:
    model4 = smf.ols(formula=formula1, data=df_fulltime).fit(cov_type='HC3')
    print(model4.summary())
    print(f"\nSample size for full-time: {len(df_fulltime)}")

    output = summary_col([model1], stars=True, float_format='%0.2f',
                         info_dict={'N': lambda x: "{0:d}".format(int(x.nobs)),
                                    'R2': lambda x: "{:.2f}".format(x.rsquared)})

except:
    print("Could not estimate full-time model")

# ============================================================================
# 6. VISUALIZATION
# ============================================================================

print("\n" + "="*60)
print("GENERATING VISUALIZATIONS")
print("="*60)

# Set style
sns.set_style("whitegrid")

# Distribution of hours by gender
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
df[df['SEX'] == 1]['UHRSWORK'].hist(bins=50, alpha=0.7, label='Male', color='blue')
df[df['SEX'] == 2]['UHRSWORK'].hist(bins=50, alpha=0.7, label='Female', color='red')

plt.xlabel('Usual Hours Worked')
plt.ylabel('Frequency')
plt.title('Distribution of Hours Worked by Gender')
plt.legend()

plt.subplot(1, 2, 2)
df.boxplot(column='UHRSWORK', by='SEX', figsize=(6, 5))
plt.suptitle('')
plt.title('Hours Worked by Gender')
plt.xlabel('Sex (1=Male, 2=Female)')
plt.ylabel('Usual Hours Worked')

plt.tight_layout()
plt.savefig('hours_by_gender.png', dpi=300, bbox_inches='tight')
print("Saved: hours_by_gender.png")

# Hours by education level and gender
plt.figure(figsize=(10, 6))
df_plot = df.groupby(['EDUC_LEVEL', 'SEX'])['UHRSWORK'].mean().reset_index()
df_pivot = df_plot.pivot(index='EDUC_LEVEL', columns='SEX', values='UHRSWORK')
df_pivot.plot(kind='bar', color=['blue', 'red'])
plt.xlabel('Education Level')
plt.ylabel('Mean Hours Worked')
plt.title('Mean Hours Worked by Education Level and Gender')
plt.legend(['Male', 'Female'])
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('hours_by_education_gender.png', dpi=300, bbox_inches='tight')
print("Saved: hours_by_education_gender.png")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)

# Save cleaned dataset
df.to_csv('cleaned_data.csv', index=False)
print("\nCleaned dataset saved to: cleaned_data.csv")

# Export regression results
with open('regression_results.txt', 'w') as f:
    f.write("="*60 + "\n")
    f.write("REGRESSION RESULTS\n")
    f.write("="*60 + "\n\n")
    f.write("MODEL 1: Categorical Education Levels\n")
    f.write(str(model1.summary()) + "\n\n")
    f.write("MODEL 2: Education Dummy Variables\n")
    f.write(str(model2.summary()) + "\n")

print("Regression results saved to: regression_results.txt")

print(output)
print('\n\n')

print(output_2)
print('\n\n')
try:
    print(output_3)
    print('\n\n')
    print(output_4)
    print('\n\n')
except:
    print("Regression model 3 and 4 could not be computed.")