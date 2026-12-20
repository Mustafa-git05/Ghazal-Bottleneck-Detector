"""
Ghazal — AI Bottleneck Detection Model
========================================
Built by Team SAQR for "Bureaucracy Buster" — InnovateX TDRA Hackathon (American University of Sharjah)

Ghazal analyzes step/time-based process traces (e.g. government workflow or
approval pipelines) to detect where processes stall, loop, or fail, classify
process outcomes, and forecast system-wide stagnation risk for the week ahead.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from datetime import timedelta, datetime
import warnings
import logging
from typing import Optional, Dict, Tuple, List
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BottleneckDetectorError(Exception):
    """Base exception for BottleneckDetector errors"""
    pass


class ModelNotTrainedError(BottleneckDetectorError):
    """Raised when attempting to use an untrained model"""
    pass


class InsufficientDataError(BottleneckDetectorError):
    """Raised when there's not enough data for analysis"""
    pass


class DataValidationError(BottleneckDetectorError):
    """Raised when data validation fails"""
    pass


class BottleneckDetector:
    def __init__(self, max_steps=10, time_threshold=100, stagnation_threshold=15):
        """
        Initialize the bottleneck detector with error handling
        """
        try:
            if max_steps <= 0:
                raise ValueError("max_steps must be positive")
            if time_threshold <= 0:
                raise ValueError("time_threshold must be positive")
            if stagnation_threshold <= 0:
                raise ValueError("stagnation_threshold must be positive")

            self.max_steps = max_steps
            self.time_threshold = time_threshold
            self.stagnation_threshold = stagnation_threshold
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.scaler = StandardScaler()
            self.is_trained = False

            logger.info(f"BottleneckDetector initialized with max_steps={max_steps}, "
                       f"time_threshold={time_threshold}, stagnation_threshold={stagnation_threshold}")
        except Exception as e:
            logger.error(f"Failed to initialize BottleneckDetector: {str(e)}")
            raise

    def _validate_dataframe(self, df: pd.DataFrame, required_columns: List[str]) -> None:
        """Validate DataFrame has required columns and data"""
        if df is None or df.empty:
            raise DataValidationError("DataFrame is empty or None")

        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            raise DataValidationError(f"Missing required columns: {missing_cols}")

        # Check for NaN in critical columns
        for col in required_columns:
            if df[col].isna().all():
                raise DataValidationError(f"Column '{col}' contains only NaN values")

    def generate_sample_data(self, n_samples=1000):
        """Generate sample data with error handling"""
        try:
            if n_samples <= 0:
                raise ValueError("n_samples must be positive")

            logger.info(f"Generating {n_samples} sample processes...")
            np.random.seed(None)
            data = []

            for i in range(n_samples):
                try:
                    process_type = np.random.choice(['success', 'failed', 'delayed'],
                                                   p=[0.9, 0.01, 0.09])

                    if process_type == 'success':
                        time_points = np.sort(np.random.uniform(0, self.time_threshold * 0.7,
                                                               np.random.randint(self.max_steps, self.max_steps + 3)))
                        steps = np.arange(len(time_points))
                        steps = steps + np.random.normal(0, 0.01, len(steps))

                    elif process_type == 'failed':
                        stuck_step = np.random.randint(2, self.max_steps - 2)
                        time_points = np.sort(np.random.uniform(0, self.time_threshold * 1.2,
                                                               np.random.randint(10, 18)))
                        steps = []
                        for t in time_points:
                            if t < self.time_threshold * 0.3:
                                steps.append(min(stuck_step, t / (self.time_threshold * 0.3) * stuck_step))
                            else:
                                steps.append(stuck_step + np.random.normal(0, 0.1))
                        steps = np.array(steps)

                    else:  # delayed
                        time_points = np.sort(np.random.uniform(0, self.time_threshold * 1.5,
                                                               np.random.randint(self.max_steps + 3, self.max_steps + 8)))
                        steps = np.arange(len(time_points))
                        stagnation_point = np.random.randint(3, 7)
                        for j, step in enumerate(steps):
                            if stagnation_point <= step <= stagnation_point + 1:
                                steps[j] = stagnation_point + np.random.normal(0, 0.05)

                    sample_df = pd.DataFrame({
                        'time': time_points,
                        'step': np.clip(steps, 0, self.max_steps),
                        'process_id': i,
                        'label': process_type
                    })
                    data.append(sample_df)

                except Exception as e:
                    logger.warning(f"Failed to generate sample {i}: {str(e)}")
                    continue

            if not data:
                raise InsufficientDataError("Failed to generate any valid samples")

            result = pd.concat(data, ignore_index=True)
            logger.info(f"Successfully generated {len(result)} data points across {n_samples} processes")
            return result

        except Exception as e:
            logger.error(f"Error in generate_sample_data: {str(e)}")
            raise

    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract features with comprehensive error handling"""
        try:
            # Validate input
            self._validate_dataframe(df, ['time', 'step', 'process_id'])

            features = []
            failed_processes = []

            for process_id in df['process_id'].unique():
                try:
                    process_data = df[df['process_id'] == process_id].sort_values('time')

                    if len(process_data) < 2:
                        logger.debug(f"Process {process_id} has insufficient data points")
                        failed_processes.append(process_id)
                        continue

                    # Basic features with safe calculations
                    total_time = process_data['time'].max() - process_data['time'].min()
                    max_step_reached = process_data['step'].max()
                    final_step = process_data['step'].iloc[-1]
                    num_data_points = len(process_data)

                    # Progress features
                    step_variance = process_data['step'].var() if len(process_data) > 1 else 0
                    step_std = process_data['step'].std() if len(process_data) > 1 else 0

                    # Rolling STD with error handling
                    process_data['rolling_std'] = process_data['step'].rolling(window=min(3, len(process_data))).std()
                    rolling_std_mean = process_data['rolling_std'].mean() if not process_data['rolling_std'].isna().all() else 0
                    rolling_std_min = process_data['rolling_std'].min() if not process_data['rolling_std'].isna().all() else 0
                    rolling_std_max = process_data['rolling_std'].max() if not process_data['rolling_std'].isna().all() else 0

                    # Backward movement detection
                    step_diff = process_data['step'].diff()
                    backward_movements = (step_diff < -0.1).sum()
                    total_backward_distance = step_diff[step_diff < 0].sum()

                    # Stagnation detection
                    time_diff = process_data['time'].diff()
                    step_progress_rate = step_diff / time_diff.replace(0, np.nan)  # Avoid division by zero
                    slow_progress_periods = (step_progress_rate < 0.01).sum()

                    # Oscillation detection
                    direction_changes = 0
                    for i in range(1, len(step_diff)-1):
                        if not pd.isna(step_diff.iloc[i]) and not pd.isna(step_diff.iloc[i+1]):
                            if step_diff.iloc[i] * step_diff.iloc[i+1] < 0:
                                direction_changes += 1

                    # Time-based features
                    time_per_step = total_time / (max_step_reached + 1) if max_step_reached > 0 else total_time

                    # Completion features
                    completion_rate = final_step / self.max_steps
                    is_completed = 1 if final_step >= self.max_steps * 0.9 else 0
                    is_overtime = 1 if total_time > self.time_threshold else 0

                    # Get label safely
                    label = process_data['label'].iloc[0] if 'label' in process_data.columns else 'unknown'

                    features.append({
                        'process_id': process_id,
                        'total_time': total_time,
                        'max_step_reached': max_step_reached,
                        'final_step': final_step,
                        'num_data_points': num_data_points,
                        'step_variance': step_variance,
                        'step_std': step_std,
                        'rolling_std_mean': rolling_std_mean,
                        'rolling_std_min': rolling_std_min,
                        'rolling_std_max': rolling_std_max,
                        'backward_movements': backward_movements,
                        'total_backward_distance': abs(total_backward_distance) if not pd.isna(total_backward_distance) else 0,
                        'slow_progress_periods': slow_progress_periods,
                        'direction_changes': direction_changes,
                        'time_per_step': time_per_step,
                        'completion_rate': completion_rate,
                        'is_completed': is_completed,
                        'is_overtime': is_overtime,
                        'label': label
                    })

                except Exception as e:
                    logger.warning(f"Failed to extract features for process {process_id}: {str(e)}")
                    failed_processes.append(process_id)
                    continue

            if not features:
                raise InsufficientDataError("No valid features could be extracted from any process")

            if failed_processes:
                logger.warning(f"Failed to process {len(failed_processes)} processes")

            result = pd.DataFrame(features)
            logger.info(f"Successfully extracted features for {len(result)} processes")
            return result

        except Exception as e:
            logger.error(f"Error in extract_features: {str(e)}")
            raise

    def train(self, training_data: pd.DataFrame) -> pd.DataFrame:
        """Train the model with proper error handling"""
        try:
            logger.info("Starting model training...")

            feature_data = self.extract_features(training_data.copy())

            if len(feature_data) < 10:
                raise InsufficientDataError("Need at least 10 processes to train the model")

            # Prepare features and labels
            feature_columns = [col for col in feature_data.columns
                             if col not in ['process_id', 'label']]
            X = feature_data[feature_columns]
            y = feature_data['label']

            # Handle missing values
            X = X.fillna(0)

            # Check for infinite values
            if np.isinf(X.values).any():
                logger.warning("Infinite values detected in features, replacing with 0")
                X = X.replace([np.inf, -np.inf], 0)

            # Scale features
            try:
                X_scaled = self.scaler.fit_transform(X)
            except Exception as e:
                raise BottleneckDetectorError(f"Feature scaling failed: {str(e)}")

            # Train model
            try:
                self.model.fit(X_scaled, y)
                self.feature_columns = feature_columns
                self.is_trained = True
                logger.info("Model training completed successfully")
            except Exception as e:
                raise BottleneckDetectorError(f"Model training failed: {str(e)}")

            return feature_data

        except Exception as e:
            logger.error(f"Error in train: {str(e)}")
            raise

    def predict(self, test_data: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """Make predictions with error handling"""
        try:
            if not self.is_trained:
                raise ModelNotTrainedError("Model must be trained before making predictions. Call train() first.")

            feature_data = self.extract_features(test_data)

            if len(feature_data) == 0:
                raise InsufficientDataError("No valid features extracted from test data")

            X = feature_data[self.feature_columns].fillna(0)

            # Handle infinite values
            if np.isinf(X.values).any():
                logger.warning("Infinite values in test data, replacing with 0")
                X = X.replace([np.inf, -np.inf], 0)

            try:
                X_scaled = self.scaler.transform(X)
                predictions = self.model.predict(X_scaled)
                probabilities = self.model.predict_proba(X_scaled)
            except Exception as e:
                raise BottleneckDetectorError(f"Prediction failed: {str(e)}")

            feature_data['predicted_label'] = predictions
            logger.info(f"Successfully made predictions for {len(feature_data)} processes")

            return feature_data, probabilities

        except Exception as e:
            logger.error(f"Error in predict: {str(e)}")
            raise

    def visualize_process(self, process_data: pd.DataFrame, process_id: Optional[int] = None,
                         save_path: Optional[str] = None) -> Tuple[Optional[int], Optional[Dict]]:
        """Visualize a single process trace with error handling"""
        try:
            if process_id is not None:
                data = process_data[process_data['process_id'] == process_id].sort_values('time')
                if len(data) == 0:
                    raise DataValidationError(f"No data found for process_id {process_id}")
            else:
                data = process_data.sort_values('time')

            if len(data) < 2:
                raise InsufficientDataError("Need at least 2 data points to visualize")

            plt.figure(figsize=(12, 8))

            # Main plot
            plt.subplot(2, 2, 1)
            plt.plot(data['time'], data['step'], 'b-', linewidth=2, alpha=0.7)
            plt.scatter(data['time'], data['step'], c='red', s=30, alpha=0.8)
            plt.axhline(y=self.max_steps, color='green', linestyle='--', alpha=0.7, label='Completion Line')
            plt.axvline(x=self.time_threshold, color='orange', linestyle='--', alpha=0.7, label='Time Threshold')
            plt.xlabel('Time')
            plt.ylabel('Step')
            plt.title(f'Process Progression (ID: {process_id if process_id else "Combined"})')
            plt.legend()
            plt.grid(True, alpha=0.3)

            # Step distribution
            plt.subplot(2, 2, 2)
            plt.hist(data['step'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            plt.xlabel('Step')
            plt.ylabel('Frequency')
            plt.title('Step Distribution')
            plt.grid(True, alpha=0.3)

            # Time progression
            plt.subplot(2, 2, 3)
            step_diff = data['step'].diff()
            plt.plot(data['time'].iloc[1:], step_diff.iloc[1:], 'g-', alpha=0.7)
            plt.axhline(y=0, color='red', linestyle='-', alpha=0.5)
            plt.xlabel('Time')
            plt.ylabel('Step Change')
            plt.title('Step Progression Rate')
            plt.grid(True, alpha=0.3)

            # Bottleneck analysis
            plt.subplot(2, 2, 4)
            bottleneck_step, bottleneck_info = self.detect_bottleneck_step(data)
            if bottleneck_step is not None:
                bottleneck_data = data[abs(data['step'] - bottleneck_step) < 1]
                plt.scatter(bottleneck_data['time'], bottleneck_data['step'],
                          c='red', s=50, alpha=0.8, label=f'Bottleneck at Step {bottleneck_step}')
                plt.plot(data['time'], data['step'], 'b-', alpha=0.3)
            else:
                plt.plot(data['time'], data['step'], 'b-', alpha=0.7)
            plt.xlabel('Time')
            plt.ylabel('Step')
            plt.title('Bottleneck Detection')
            plt.legend()
            plt.grid(True, alpha=0.3)

            plt.tight_layout()

            if save_path:
                try:
                    plt.savefig(save_path, dpi=300, bbox_inches='tight')
                    logger.info(f"Visualization saved to {save_path}")
                except Exception as e:
                    logger.error(f"Failed to save visualization: {str(e)}")

            plt.show()
            return bottleneck_step, bottleneck_info

        except Exception as e:
            logger.error(f"Error in visualize_process: {str(e)}")
            plt.close('all')  # Clean up any partial plots
            raise

    def detect_bottleneck_step(self, process_data: pd.DataFrame) -> Tuple[Optional[int], Optional[Dict]]:
        """Detect the step where a process is most likely bottlenecked"""
        try:
            if len(process_data) < 2:
                return None, None

            process_data = process_data.sort_values('time')
            step_diff = process_data['step'].diff()

            bottleneck_candidates = {}

            for step, diff in zip(process_data['step'], step_diff):
                step_rounded = int(round(step))
                if 0 <= step_rounded <= 1 or step_rounded == self.max_steps:
                    continue

                if step_rounded not in bottleneck_candidates:
                    bottleneck_candidates[step_rounded] = {'backward_count': 0, 'time_spent': 0}

                if not pd.isna(diff) and diff < -0.1:
                    bottleneck_candidates[step_rounded]['backward_count'] += 1

            # Calculate time spent at each step
            for step_num in bottleneck_candidates:
                step_data = process_data[abs(process_data['step'] - step_num) < 0.5]
                if len(step_data) > 0:
                    bottleneck_candidates[step_num]['time_spent'] = step_data['time'].max() - step_data['time'].min()

            if bottleneck_candidates:
                bottleneck_step = max(bottleneck_candidates.keys(),
                                    key=lambda x: bottleneck_candidates[x]['backward_count'] * 10 +
                                                bottleneck_candidates[x]['time_spent'])
                return bottleneck_step, bottleneck_candidates[bottleneck_step]

            return None, None

        except Exception as e:
            logger.error(f"Error in detect_bottleneck_step: {str(e)}")
            return None, None

    def analyze_system_health(self, data: pd.DataFrame, success_threshold=0.80,
                             stagnation_threshold=0.15) -> Dict:
        """Evaluate system-wide performance with error handling"""
        try:
            logger.info("Analyzing system health...")

            feature_data = self.extract_features(data.copy())

            if len(feature_data) == 0:
                raise InsufficientDataError("No valid features to analyze")

            total = len(feature_data)

            # System-wide metrics
            success_rate = (feature_data['is_completed'] == 1).mean()
            stagnation_rate = (feature_data['slow_progress_periods'] > 0).mean()
            failure_rate = (feature_data['is_completed'] == 0).mean()
            avg_rolling_std = feature_data['rolling_std_mean'].mean()

            print("\n=== SYSTEM-WIDE PERFORMANCE ===")
            print(f"Total processes analyzed: {total}")
            print(f"Success rate: {success_rate*100:.2f}%")
            print(f"Failure rate: {failure_rate*100:.2f}%")
            print(f"Stagnation rate: {stagnation_rate*100:.2f}%")
            print(f"Average rolling std: {avg_rolling_std:.4f}")

            # Count bottlenecks
            bottleneck_counts = {}
            for pid in data['process_id'].unique():
                p = data[data['process_id'] == pid]
                step, info = self.detect_bottleneck_step(p)
                if step is not None:
                    bottleneck_counts[step] = bottleneck_counts.get(step, 0) + 1

            if bottleneck_counts:
                worst_step = max(bottleneck_counts, key=bottleneck_counts.get)
                print(f"\nMost common bottleneck step: Step {worst_step} ({bottleneck_counts[worst_step]} occurrences)")
            else:
                print("\nNo bottlenecks detected across the system.")

            # Final system verdict
            bottleneck_detected = False

            if success_rate < success_threshold:
                print(f"⚠ Success rate below threshold ({success_threshold*100:.0f}%)")
                bottleneck_detected = True

            if stagnation_rate > stagnation_threshold:
                print(f"⚠ Stagnation rate above threshold ({stagnation_threshold*100:.0f}%)")
                bottleneck_detected = True

            if bottleneck_detected:
                print("\n🔴 FINAL VERDICT: SYSTEM BOTTLENECK DETECTED")
            else:
                print("\n🟢 FINAL VERDICT: SYSTEM OPERATING NORMALLY")

            # System health graph
            try:
                plt.figure(figsize=(8, 5))
                metrics = ['Success', 'Failure', 'Stagnation']
                values = [success_rate, failure_rate, stagnation_rate]

                plt.bar(metrics, values, color=['green', 'red', 'orange'])
                plt.ylim(0, 1)
                plt.title("System Health Summary")
                plt.ylabel("Rate")
                plt.grid(axis='y', linestyle='--', alpha=0.4)
                plt.tight_layout()
                plt.show()
            except Exception as e:
                logger.warning(f"Could not display system health graph: {str(e)}")

            return {
                "success_rate": success_rate,
                "failure_rate": failure_rate,
                "stagnation_rate": stagnation_rate,
                "avg_rolling_std": avg_rolling_std,
                "bottleneck_detected": bottleneck_detected
            }

        except Exception as e:
            logger.error(f"Error in analyze_system_health: {str(e)}")
            raise

    def log_system_health(self, date, system_report: Dict, path="system_health_history.csv") -> pd.DataFrame:
        """Log system health with error handling"""
        try:
            row = {
                "date": pd.to_datetime(date),
                "success_rate": system_report["success_rate"],
                "failure_rate": system_report["failure_rate"],
                "stagnation_rate": system_report["stagnation_rate"],
                "bottleneck_detected": int(system_report["bottleneck_detected"])
            }
            df_row = pd.DataFrame([row])

            try:
                existing = pd.read_csv(path, parse_dates=["date"])
                df = pd.concat([existing, df_row], ignore_index=True)
            except FileNotFoundError:
                logger.info(f"Creating new health log file: {path}")
                df = df_row

            df.sort_values("date", inplace=True)
            df.to_csv(path, index=False)
            logger.info(f"System health logged for {date}")
            return df

        except Exception as e:
            logger.error(f"Error logging system health: {str(e)}")
            raise

    def build_time_series_features(self, history_df: pd.DataFrame, target_col="stagnation_rate",
                                   max_lag=7) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, List[str]]:
        """Build time series features with error handling"""
        try:
            if len(history_df) < max_lag + 1:
                raise InsufficientDataError(f"Need at least {max_lag + 1} days of history")

            required_cols = ["date", target_col]
            missing = set(required_cols) - set(history_df.columns)
            if missing:
                raise DataValidationError(f"Missing columns in history: {missing}")

            df = history_df[required_cols].copy().sort_values("date")
            df["day_of_week"] = df["date"].dt.dayofweek
            df["day_of_month"] = df["date"].dt.day
            df["month"] = df["date"].dt.month

            # Lags
            for lag in range(1, max_lag + 1):
                df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)

            # Rolling stats
            df[f"{target_col}_roll_mean_3"] = df[target_col].rolling(3).mean()
            df[f"{target_col}_roll_mean_7"] = df[target_col].rolling(7).mean()

            df = df.dropna().reset_index(drop=True)

            if len(df) == 0:
                raise InsufficientDataError("Not enough data after creating lagged features")

            feature_cols = [c for c in df.columns if c not in ["date", target_col]]
            X = df[feature_cols]
            y = df[target_col]

            return df, X, y, feature_cols

        except Exception as e:
            logger.error(f"Error building time series features: {str(e)}")
            raise

    def train_bottleneck_forecaster(self, history_path="system_health_history.csv",
                                    target_col="stagnation_rate") -> Dict:
        """Train forecasting model with error handling and return R² scores"""
        try:
            logger.info("Training bottleneck forecaster...")

            try:
                history_df = pd.read_csv(history_path, parse_dates=["date"])
            except FileNotFoundError:
                raise DataValidationError(f"History file not found: {history_path}. Generate history data first.")

            if len(history_df) < 8:
                raise InsufficientDataError("Need at least 8 days of history to train forecast model")

            history_df = history_df[["date", target_col]].copy()

            df, X, y, feature_cols = self.build_time_series_features(history_df, target_col=target_col)

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, shuffle=False  # Don't shuffle time series!
            )

            self.forecast_model = RandomForestRegressor(n_estimators=200, random_state=42)
            self.forecast_model.fit(X_train, y_train)

            train_r2 = self.forecast_model.score(X_train, y_train)
            test_r2 = self.forecast_model.score(X_test, y_test)

            self.forecast_feature_cols = feature_cols
            self.forecast_target_col = target_col
            self.history_df = history_df

            self.forecast_metrics = {
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_samples': len(X_train),
                'test_samples': len(X_test)
            }

            logger.info(f"Forecast model trained - Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f}")

            return {
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_samples': len(X_train),
                'test_samples': len(X_test),
                'trained_df': df
            }

        except Exception as e:
            logger.error(f"Error training forecaster: {str(e)}")
            raise

    def forecast_bottlenecks_next_7_days(self) -> pd.DataFrame:
        """Forecast bottlenecks with error handling"""
        try:
            if not hasattr(self, "forecast_model"):
                raise ModelNotTrainedError("Forecast model not trained. Call train_bottleneck_forecaster() first.")

            logger.info("Forecasting next 7 days...")

            df = self.history_df.copy()
            last_date = df["date"].max()
            preds = []

            for i in range(1, 8):
                next_date = last_date + timedelta(days=i)

                row = {
                    "date": next_date,
                    "day_of_week": next_date.dayofweek,
                    "day_of_month": next_date.day,
                    "month": next_date.month,
                }

                for lag in range(1, 8):
                    col = f"{self.forecast_target_col}_lag_{lag}"
                    row[col] = df[self.forecast_target_col].iloc[-lag]

                temp = pd.DataFrame([row])

                recent = df[self.forecast_target_col].iloc[-7:]
                temp[f"{self.forecast_target_col}_roll_mean_3"] = recent.iloc[-3:].mean()
                temp[f"{self.forecast_target_col}_roll_mean_7"] = recent.mean()

                X_next = temp[self.forecast_feature_cols]
                y_pred = self.forecast_model.predict(X_next)[0]

                preds.append({"date": next_date, "predicted_stagnation_rate": y_pred})

                df = pd.concat([
                    df,
                    pd.DataFrame([{"date": next_date, self.forecast_target_col: y_pred}])
                ], ignore_index=True)

            result = pd.DataFrame(preds)
            logger.info("7-day forecast completed")
            return result

        except Exception as e:
            logger.error(f"Error in forecast: {str(e)}")
            raise

    def plot_forecast(self, forecast_df: pd.DataFrame, stagnation_threshold=0.15,
                     save_path: Optional[str] = None) -> None:
        """Plot 7-day forecast with error handling"""
        try:
            if forecast_df is None or len(forecast_df) == 0:
                raise DataValidationError("Forecast DataFrame is empty")

            if "predicted_stagnation_rate" not in forecast_df.columns:
                raise DataValidationError("Forecast must contain 'predicted_stagnation_rate' column")

            plt.figure(figsize=(12, 6))

            plt.plot(
                forecast_df["date"],
                forecast_df["predicted_stagnation_rate"],
                marker="o",
                linewidth=2.5,
                color="#2E86DE",
                label="Predicted Stagnation Rate",
                markersize=8
            )

            plt.axhline(
                stagnation_threshold,
                color="#EE5A6F",
                linestyle="--",
                linewidth=2,
                label=f"Stagnation Threshold ({stagnation_threshold*100:.0f}%)"
            )

            plt.fill_between(
                forecast_df["date"],
                stagnation_threshold,
                1,
                alpha=0.1,
                color="red",
                label="Danger Zone"
            )

            plt.title("7-Day Forecast of System Stagnation Rate", fontsize=16, fontweight='bold', pad=20)
            plt.xlabel("Date", fontsize=12, fontweight='bold')
            plt.ylabel("Predicted Stagnation Rate", fontsize=12, fontweight='bold')
            plt.ylim(0, max(1, forecast_df["predicted_stagnation_rate"].max() * 1.1))
            plt.grid(True, linestyle="--", alpha=0.3)
            plt.legend(loc='best', fontsize=10)

            plt.gcf().autofmt_xdate()

            for idx, row in forecast_df.iterrows():
                plt.text(
                    row["date"],
                    row["predicted_stagnation_rate"] + 0.02,
                    f'{row["predicted_stagnation_rate"]:.2%}',
                    ha='center',
                    fontsize=9,
                    fontweight='bold'
                )

            plt.tight_layout()

            if save_path:
                try:
                    plt.savefig(save_path, dpi=300, bbox_inches='tight')
                    logger.info(f"Forecast plot saved to {save_path}")
                except Exception as e:
                    logger.warning(f"Could not save forecast plot: {str(e)}")

            plt.show()
            logger.info("Forecast plot displayed successfully")

        except Exception as e:
            logger.error(f"Error plotting forecast: {str(e)}")
            plt.close('all')
            raise


def load_excel_data(file_path: str) -> Optional[pd.DataFrame]:
    """Load data from Excel with comprehensive error handling"""
    try:
        logger.info(f"Loading data from {file_path}")
        df = pd.read_excel(file_path)

        required_columns = ['time', 'step', 'process_id']
        if not all(col in df.columns for col in required_columns):
            raise DataValidationError(f"Excel file must contain columns: {required_columns}")

        logger.info(f"Successfully loaded {len(df)} rows from Excel")
        return df

    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        return None
    except Exception as e:
        logger.error(f"Error loading Excel file: {str(e)}")
        return None


def main():
    """End-to-end demo: train, evaluate, analyze system health, and forecast."""
    try:
        print("Ghazal — AI Bottleneck Detection Model")
        print("=" * 60)

        detector = BottleneckDetector(max_steps=10, time_threshold=100, stagnation_threshold=15)

        print("\nGenerating sample data...")
        sample_data = detector.generate_sample_data(n_samples=500)

        try:
            sample_data.to_excel('sample_bottleneck_data.xlsx', index=False)
            print("Sample data saved to 'sample_bottleneck_data.xlsx'")
        except Exception as e:
            logger.warning(f"Could not save sample data: {str(e)}")

        print("\nTraining the model...")
        feature_data = detector.train(sample_data)
        print(f"Model trained on {len(feature_data)} processes")

        print("\nTesting the model...")
        test_data = detector.generate_sample_data(n_samples=100)
        predictions, probabilities = detector.predict(test_data)

        print("\nModel Performance:")
        y_true = predictions['label']
        y_pred = predictions['predicted_label']
        print(classification_report(y_true, y_pred))

        print("\n" + "=" * 60)
        print("SYSTEM HEALTH & FORECASTING")
        print("=" * 60)

        system_report = detector.analyze_system_health(sample_data)

        print("\nGenerating historical system health data (15 days)...")
        history_data = []

        for i in range(15, 0, -1):
            daily_data = detector.generate_sample_data(n_samples=200)
            daily_report = {
                "success_rate": (daily_data.groupby('process_id')['label'].first() == 'success').mean(),
                "failure_rate": (daily_data.groupby('process_id')['label'].first() == 'failed').mean(),
                "stagnation_rate": np.random.uniform(0.05, 0.25),
                "bottleneck_detected": bool(np.random.choice([0, 1], p=[0.7, 0.3]))
            }

            fake_date = datetime.today().date() - timedelta(days=i)
            history_data.append({
                "date": fake_date,
                "stagnation_rate": daily_report["stagnation_rate"]
            })

            detector.log_system_health(fake_date, daily_report)

        detector.log_system_health(datetime.today().date(), system_report)

        print(f"Historical data created: {len(history_data) + 1} days")

        print("\nTraining forecast model...")
        try:
            forecast_results = detector.train_bottleneck_forecaster()

            print("\nForecast model trained successfully")
            print("\n" + "=" * 60)
            print("FORECAST MODEL PERFORMANCE")
            print("=" * 60)
            print(f"Training Set:")
            print(f"  -Samples: {forecast_results['train_samples']}")
            print(f"  -R² Score: {forecast_results['train_r2']:.4f}")
            print(f"\nTest Set:")
            print(f"  -Samples: {forecast_results['test_samples']}")
            print(f"  -R² Score: {forecast_results['test_r2']:.4f}")

            if forecast_results['test_r2'] > 0.7:
                print(f"\nExcellent forecast accuracy (R² > 0.7)")
            elif forecast_results['test_r2'] > 0.5:
                print(f"\nModerate forecast accuracy (R² > 0.5)")
            else:
                print(f"\nLow forecast accuracy (R² < 0.5) - predictions may be unreliable")

            r2_diff = forecast_results['train_r2'] - forecast_results['test_r2']
            if r2_diff > 0.2:
                print(f"Warning: Possible overfitting detected (Train-Test gap: {r2_diff:.4f})")
            else:
                print(f"Model generalization looks good (Train-Test gap: {r2_diff:.4f})")

            print("=" * 60)

        except Exception as e:
            logger.error(f"Could not train forecaster: {str(e)}")
            return detector, sample_data

        print("\nGenerating 7-day forecast...")
        forecast_df = detector.forecast_bottlenecks_next_7_days()

        print("\nForecast Results:")
        print(forecast_df.to_string(index=False))

        high_risk_days = forecast_df[forecast_df['predicted_stagnation_rate'] > 0.15]
        if len(high_risk_days) > 0:
            print(f"\nWARNING: {len(high_risk_days)} days predicted to exceed stagnation threshold!")
            print(high_risk_days[['date', 'predicted_stagnation_rate']].to_string(index=False))
        else:
            print("\n✓ All forecasted days within acceptable stagnation levels")

        print("\n📈 Displaying forecast visualization...")
        detector.plot_forecast(forecast_df)

        return detector, sample_data

    except Exception as e:
        logger.error(f"Fatal error in main: {str(e)}")
        raise


if __name__ == "__main__":
    try:
        detector, data = main()
        print("\n✓ Execution completed successfully!")
    except Exception as e:
        print(f"\n✗ Execution failed: {str(e)}")
        import traceback
        traceback.print_exc()
