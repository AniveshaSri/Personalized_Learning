"""
train_model.py

Assumptions:
- Place CSV files in these folders (names are examples):
  backend/data/topics/       -> udemy_courses.csv, online_free_courses_view_rate.csv, merged_dataset.csv (or appropriate)
  backend/data/styles/       -> learning_styles-AI_Personalized_Learning.csv, student_education_dataset.csv
  backend/data/performance/  -> student_performance.csv, student_performance(2).csv

This script uses your provided column names:
- Topics:
  - Books: Book_Name, Book_Price, Book_Author, Book_Rating, Book_release_date, Book_Image
  - Videos/Playlists: playlist_id, playlist_title, playlist_owner_id, playlist_length, playlist_views,
    video_id, video_title, video_views, video_length, video_desciption, video_keywords, video_rating
  - Courses: course_id, course_title, url, is_paid, price, num_subscribers, num_reviews,
    num_lectures, level, content_duration, published_timestamp, subject

- Learning styles:
  - age, gender, education_level, learning_style, previous_gpa, completed_modules,
    avg_time_per_module, engagement_score, distraction_events, quiz_accuracy,
    feedback_score, contextual_difficulty_level, recommended_path, actual_path_followed,
    path_efficiency_score, final_assessment_score, learning_outcome

- Performance:
  - AcademicScore, CourseParticipation, AttendanceRate, PhysicalActivity, EmotionEngagement,
    LearningStyle, DeviceUsage, FeedbackScore, StudentPerformance

Outputs:
- backend/ml_model/model.pkl
- backend/ml_model/scaler.pkl
- backend/ml_model/labelencoder_learning_style.pkl
- backend/ml_model/meta.json
"""
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

BASE = Path(__file__).resolve().parent
DATA_TOPICS = BASE / "data" / "topics"
DATA_STYLES = BASE / "data" / "styles"
DATA_PERF = BASE / "data" / "performance"
OUTDIR = BASE / "ml_model"
OUTDIR.mkdir(exist_ok=True)

# Helper to safely read CSVs in a folder
def read_all_csvs(folder: Path):
    frames = []
    if not folder.exists():
        print(f"Folder not found: {folder} (skipping)")
        return frames
    for p in sorted(folder.glob("*.csv")):
        try:
            df = pd.read_csv(p, low_memory=False)
            print(f"Loaded {p.name} with columns: {list(df.columns)[:20]}")
            df['_source_file'] = p.name
            frames.append(df)
        except Exception as e:
            print(f"Failed to read {p}: {e}")
    return frames

# Read data
topic_frames = read_all_csvs(DATA_TOPICS)
style_frames = read_all_csvs(DATA_STYLES)
perf_frames = read_all_csvs(DATA_PERF)

if len(perf_frames) == 0:
    raise SystemExit("No performance CSVs found under backend/data/performance/. Place your files there and re-run.")

# Combine performance frames into a single students dataframe
# If student_id exists use it; otherwise concatenate
def combine_perf(frames):
    # normalize column names (strip spaces)
    for df in frames:
        df.columns = [c.strip() for c in df.columns]
    # try to merge on 'student_id' if present
    if any('student_id' in [c.lower() for c in df.columns] for df in frames):
        # rename student id columns to student_id uniformly
        for i, df in enumerate(frames):
            for c in df.columns:
                if c.lower() == 'student_id':
                    df.rename(columns={c: 'student_id'}, inplace=True)
        base = frames[0]
        for other in frames[1:]:
            try:
                base = base.merge(other, on='student_id', how='outer', suffixes=("", "_r"))
            except Exception:
                base = pd.concat([base, other], ignore_index=True, sort=False)
        return base
    else:
        # just concat rows
        return pd.concat(frames, ignore_index=True, sort=False)

students = combine_perf(perf_frames)
students.columns = [c.strip() for c in students.columns]
print("Combined students columns:", list(students.columns)[:60])

# ---------- Compute performance_score ----------
# Prefer 'AcademicScore' if present, else aggregate relevant numeric columns.
def compute_performance_score(df):
    # normalize col names lower-case map
    cols = {c.lower(): c for c in df.columns}
    if 'academicscore' in cols:
        s = pd.to_numeric(df[cols['academicscore']], errors='coerce')
    elif 'finalgrade' in cols:
        s = pd.to_numeric(df[cols['finalgrade']], errors='coerce')
    elif 'studentscore' in cols:
        s = pd.to_numeric(df[cols['studentscore']], errors='coerce')
    else:
        # choose numeric columns that look like performance indicators
        candidate = []
        for k in ['academic','exam','score','grade','performance','attendance','participation']:
            for c in df.columns:
                if k in c.lower() and df[c].dtype.kind in 'bifc':
                    candidate.append(c)
        if candidate:
            s = df[candidate].select_dtypes(include=[np.number]).mean(axis=1)
        else:
            # fallback: try known columns from your list
            fallback_cols = []
            for name in ['AcademicScore','CourseParticipation','AttendanceRate','StudentPerformance','FeedbackScore','ExamScore']:
                if name in df.columns:
                    fallback_cols.append(name)
            if fallback_cols:
                s = df[fallback_cols].select_dtypes(include=[np.number]).mean(axis=1)
            else:
                s = pd.Series(50, index=df.index)
    s = pd.to_numeric(s, errors='coerce')
    s = s.fillna(s.median() if not s.isna().all() else 50.0).astype(float)
    # scale to 0-100 if needed
    if s.max() <= 1.01:
        s = s * 100
    # if values are large, compress to 0-100 by percentile scaling
    if s.max() > 100:
        s = 100 * (s - s.min()) / (s.max() - s.min() + 1e-9)
    return s.clip(0,100)

students['performance_score'] = compute_performance_score(students)
print("Performance score computed: min/max", students['performance_score'].min(), students['performance_score'].max())

# ---------- Compute learning_style -----------
# Prefer explicit 'learning_style' column; else try others
ls_col = None
for c in students.columns:
    if 'learning' in c.lower() and 'style' in c.lower():
        ls_col = c
        break
if not ls_col:
    # try to harvest from style_frames
    if len(style_frames) > 0:
        style_df = pd.concat(style_frames, ignore_index=True, sort=False)
        style_df.columns = [c.strip() for c in style_df.columns]
        # try common col names
        for c in style_df.columns:
            if 'learning' in c.lower() and 'style' in c.lower():
                ls_col = c
                break

if ls_col and ls_col in students.columns:
    students['learning_style_raw'] = students[ls_col].astype(str).fillna('unknown')
    print(f"Using learning style from students column: {ls_col}")
else:
    # fallback: if 'LearningStyle' present in students or style_frames
    if 'LearningStyle' in students.columns:
        students['learning_style_raw'] = students['LearningStyle'].astype(str).fillna('unknown')
    elif len(style_frames) > 0:
        # sample or map style frame values to students (best-effort)
        style_df = pd.concat(style_frames, ignore_index=True, sort=False)
        style_col = None
        for c in style_df.columns:
            if 'learning' in c.lower() and 'style' in c.lower():
                style_col = c; break
        if style_col:
            # if student count matches style_df count, assign by index; else sample
            if len(style_df) >= len(students):
                students['learning_style_raw'] = style_df[style_col].astype(str).iloc[:len(students)].values
            else:
                # sample
                students['learning_style_raw'] = style_df[style_col].astype(str).sample(len(students), replace=True).values
            print("Assigned learning_style from style_frames (best-effort).")
        else:
            students['learning_style_raw'] = 'unknown'
            print("No learning_style available; filled with 'unknown'.")
    else:
        students['learning_style_raw'] = 'unknown'
        print("No style frames available; defaulting learning_style_raw to 'unknown'.")

# canonicalize common labels
def canonical_style(x):
    if not isinstance(x, str): return 'other'
    s = x.lower().strip()
    if any(k in s for k in ['visual','video','diagram','image']): return 'visual'
    if any(k in s for k in ['auditory','audio','listen','aural','podcast']): return 'auditory'
    if any(k in s for k in ['read','writing','text','reading']): return 'reading'
    if any(k in s for k in ['kinest','kina','hands','do','tactile']): return 'kinesthetic'
    return 'other'

students['learning_style'] = students['learning_style_raw'].apply(canonical_style)
print("Learning style distribution:\n", students['learning_style'].value_counts().to_dict())

# ---------- Compute topic_score ----------
# Build a popularity map from topics frames (courses, videos, books)
topic_pop = {}
for tf in topic_frames:
    lower_cols = [c.lower() for c in tf.columns]
    # courses: num_subscribers, num_reviews, subject, course_title
    if any('num_subscribers' in c.lower() for c in tf.columns):
        # use num_subscribers as popularity
        subs_col = None
        for c in tf.columns:
            if 'num_subscribers' in c.lower(): subs_col = c; break
        title_col = None
        for c in tf.columns:
            if any(k in c.lower() for k in ['title','name','course']): title_col = c; break
        if subs_col and title_col:
            for t, v in tf[[title_col, subs_col]].fillna('').itertuples(index=False, name=None):
                key = str(t).strip().lower()
                try:
                    val = float(v)
                except:
                    val = 0.0
                topic_pop[key] = topic_pop.get(key, 0.0) + float(val)
    # videos: video_views, video_title
    if any('video_views' in c.lower() for c in tf.columns):
        vv = None; vt = None
        for c in tf.columns:
            if 'video_views' in c.lower(): vv = c
            if 'video_title' in c.lower(): vt = c
        if vv and vt:
            for t, v in tf[[vt, vv]].fillna('').itertuples(index=False, name=None):
                key = str(t).strip().lower()
                try:
                    val = float(v)
                except:
                    val = 0.0
                topic_pop[key] = topic_pop.get(key, 0.0) + float(val)
    # books: Book_Rating
    if any('book_rating' in c.lower() for c in tf.columns):
        br = None; bn = None
        for c in tf.columns:
            if 'book_rating' in c.lower(): br = c
            if 'book_name' in c.lower(): bn = c
        if br and bn:
            for t, v in tf[[bn, br]].fillna('').itertuples(index=False, name=None):
                key = str(t).strip().lower()
                try:
                    val = float(v)
                except:
                    val = 0.0
                topic_pop[key] = topic_pop.get(key, 0.0) + float(val) * 10.0  # weight ratings

print("Built topic_pop with entries:", len(topic_pop))

# Now compute topic_score per student using 'OnlineCourses' or 'online' like fields or sample/popularity median
def compute_topic_score(row):
    keys = [c for c in students.columns if 'online' in c.lower() or 'course' in c.lower() or 'interest' in c.lower()]
    candidates = []
    for k in keys:
        v = row.get(k, None)
        if pd.isna(v) or v is None or str(v).strip()=='':
            continue
        candidates.append(str(v))
    if len(candidates) == 0:
        # fallback: use median popularity level
        vals = list(topic_pop.values())
        return float(np.median(vals)) if vals else 50.0
    total = 0.0; cnt = 0
    for cand in candidates:
        # split into tokens, try exact matches
        parts = [p.strip().lower() for p in str(cand).replace(';',',').split(',') if p.strip()]
        for p in parts:
            if p in topic_pop:
                total += topic_pop[p]; cnt += 1
            else:
                # try fuzzy contains
                found = False
                for k in list(topic_pop.keys())[:5000]:
                    if p in k or k in p:
                        total += topic_pop[k]; cnt += 1
                        found = True
                        break
                if not found:
                    # give small default
                    total += np.median(list(topic_pop.values())) if topic_pop else 50.0
                    cnt += 1
    return float(total / max(cnt, 1))

students['topic_score_raw'] = students.apply(compute_topic_score, axis=1)
# normalize to 0-100
if students['topic_score_raw'].isna().all():
    students['topic_score'] = 50.0
else:
    mn = students['topic_score_raw'].min()
    mx = students['topic_score_raw'].max()
    if mx - mn > 1e-9:
        students['topic_score'] = 100.0 * (students['topic_score_raw'] - mn) / (mx - mn)
    else:
        students['topic_score'] = 50.0

print("Topic score min/max:", students['topic_score'].min(), students['topic_score'].max())

# Prepare final feature DataFrame
feat = students[['performance_score', 'learning_style', 'topic_score']].copy().reset_index(drop=True)

# Label encode learning_style
le = LabelEncoder()
feat['learning_style_enc'] = le.fit_transform(feat['learning_style'].astype(str))

# X and target y (synthesized): weigh performance and topic_score to produce a 0-100 level
X = feat[['learning_style_enc', 'performance_score', 'topic_score']].astype(float)
y = 0.65 * feat['performance_score'].values + 0.35 * feat['topic_score'].values
y = np.clip(y, 0, 100)

# scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# train/test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.15, random_state=42)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

print("Train R^2:", model.score(X_train, y_train))
print("Test R^2 :", model.score(X_test, y_test))

# Save artifacts
joblib.dump(model, OUTDIR / 'model.pkl')
joblib.dump(scaler, OUTDIR / 'scaler.pkl')
joblib.dump(le, OUTDIR / 'labelencoder_learning_style.pkl')

meta = {
    'features': ['learning_style_enc', 'performance_score', 'topic_score'],
    'learning_style_classes': list(le.classes_)
}
with open(OUTDIR / 'meta.json', 'w') as f:
    json.dump(meta, f, indent=2)

print("Saved model and artifacts to", OUTDIR)
print("Done.")
