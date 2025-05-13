import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import tensorflow_recommenders as tfrs
import joblib
from sklearn.decomposition import PCA
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import streamlit.components.v1 as components
from difflib import get_close_matches

class SalesRepRecommendationModel(tfrs.models.Model):
    def __init__(self, lead_features, sales_rep_features):
        super().__init__()

        if isinstance(lead_features, list):
            lead_features = np.array(lead_features)
        if isinstance(sales_rep_features, list):
            sales_rep_features = np.array(sales_rep_features)

        self.lead_features = lead_features 
        self.sales_rep_features = sales_rep_features
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=0.0008)  

        
        self.lead_embedding = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(lead_features.shape[1],)),
            tf.keras.layers.Dense(223, activation='relu'),
            tf.keras.layers.Dropout(0.4),  
        ])

        self.sales_rep_embedding = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(sales_rep_features.shape[1],)),
            tf.keras.layers.Dense(223, activation='relu'),
            tf.keras.layers.Dropout(0.4), 
        ])

    def call(self, inputs):
        leads, sales_reps = inputs
        lead_embedding = self.lead_embedding(leads)
        sales_rep_embedding = self.sales_rep_embedding(sales_reps)
        return tf.keras.layers.Dot(axes=1)([lead_embedding, sales_rep_embedding])

    
    def compute_loss(self, inputs, training=False):
        # tf.print("Input shape", inputs[2][:5])
        leads, sales_reps, interactions = inputs

        lead_embeddings = self.lead_embedding(leads)
        sales_rep_embeddings = self.sales_rep_embedding(sales_reps)

        lead_embeddings_normalized = tf.nn.l2_normalize(lead_embeddings, axis=1)
        sales_rep_embeddings_normalized = tf.nn.l2_normalize(sales_rep_embeddings, axis=1)

        cosine_similarity = tf.keras.layers.Dot(axes=1)([lead_embeddings_normalized, sales_rep_embeddings_normalized])
        mse_loss = tf.keras.losses.MeanSquaredError()
        loss = mse_loss(interactions, cosine_similarity)
        
        return loss
    def get_config(self):
        config = super().get_config()
        config.update({
            'lead_features': self.lead_features,
            'sales_rep_features': self.sales_rep_features,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(
            lead_features=config['lead_features'],
            sales_rep_features=config['sales_rep_features']
        )

sales_rep_model = tf.keras.models.load_model('sales_rep_recommendation/sales_rep_recommendation_model.h5', custom_objects={'SalesRepRecommendationModel': SalesRepRecommendationModel}, compile=False)
implementation_duration_model = joblib.load('implementation_duration_model/implementation_duration_model.pkl')

ohe_leads = joblib.load('sales_rep_recommendation/ohe_leads.pkl')
scaler_leads = joblib.load('sales_rep_recommendation/scaler_leads.pkl')
sales_rep_embeddings = np.load('sales_rep_recommendation/sales_rep_embeddings.npy')
sales_rep = pd.read_csv('sales_rep_recommendation/sales_rep.csv')
ohe_sales_reps = joblib.load('sales_rep_recommendation/ohe_sales_reps.pkl')
scaler_sales_reps = joblib.load('sales_rep_recommendation/scaler_sales_reps.pkl')

merged_dataset = pd.read_csv('sales_rep_recommendation/merged_dataset.csv')
original_data = pd.read_csv('sales_rep_recommendation/Activity_logs.csv')

implementation_df = pd.read_csv("implementation_duration_model/implementation_data.csv")
label_enc = joblib.load('implementation_duration_model/label_encoders.pkl')
scaler_impl = joblib.load('implementation_duration_model/scaler.pkl')

xgb_classifier = joblib.load('deal_classification/xgb_classifer.pkl')
label_encoder = joblib.load('deal_classification/label_encoder.pkl')
scaler = joblib.load('deal_classification/scaler.pkl')
target_encoder = joblib.load('deal_classification/target_encoder.pkl')

deal_closure_model = joblib.load('deal_classification/deal_closure_model.pkl')
deal_closure_label_encoder = joblib.load('deal_classification/deal_closure_label_encoders.pkl')
deal_closure_scaler = joblib.load('deal_classification/deal_closure_scaler.pkl')

def plot_sales_rep_embeddings(sales_rep_embeddings, sales_rep_details):
    pca = PCA(n_components=2)
    sales_rep_embeddings_2d_pca = pca.fit_transform(sales_rep_embeddings)

    sales_rep_df_pca = pd.DataFrame(sales_rep_embeddings_2d_pca, columns=['x', 'y'])
    sales_rep_df_pca['SalesRepID'] = sales_rep_details['SalesRepID']

    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=sales_rep_df_pca, x='x', y='y', hue='SalesRepID', palette='viridis', legend='full')
    plt.title('PCA Visualization of Sales Rep Embeddings')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid()
    st.pyplot(plt)

def filter_latest_unique_days(df, timestamp_col='Timestamp', days_limit=7):
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df_sorted = df.sort_values(by=timestamp_col, ascending=False)

    unique_days = set()
    filtered_rows = []

    for _, row in df_sorted.iterrows():
        current_day = row[timestamp_col].date()  

        if current_day not in unique_days:
            unique_days.add(current_day)
        filtered_rows.append(row)
        if len(unique_days) == days_limit:
            break
    df_filtered = pd.DataFrame(filtered_rows)

    return df_filtered[['AccountID', 'SalesRepID', timestamp_col]]


def get_sales_rep_lead_counts(df, timestamp_col='Timestamp', days_limit=7):
    df_filtered = filter_latest_unique_days(df, timestamp_col, days_limit)
    unique_leads = df_filtered[['AccountID', 'SalesRepID']].drop_duplicates()

    lead_count_per_rep = unique_leads.groupby('SalesRepID').size().reset_index(name='LeadCount')
    lead_count_dict = lead_count_per_rep.set_index('SalesRepID')['LeadCount'].to_dict()

    return lead_count_dict

lead_count_dict = get_sales_rep_lead_counts(original_data, days_limit=7)

def recommend_sales_reps_for_new_lead(new_lead, model, ohe_leads, scaler_leads, sales_rep_embeddings, sales_rep_details, lead_count_dict, threshold=3, top_k=3):
    new_lead_df = pd.DataFrame([new_lead])
    new_lead_categorical = ohe_leads.transform(new_lead_df[['Source', 'Stage']])
    new_lead_numerical = scaler_leads.transform(new_lead_df[['Headcount', 'AnnualRevenue']])
    new_lead_combined = np.hstack([new_lead_numerical, new_lead_categorical])
    new_lead_combined_tensor = tf.convert_to_tensor(new_lead_combined, dtype=tf.float32)
    new_lead_embedding = model.lead_embedding(new_lead_combined_tensor)
    new_lead_embedding_normalized = tf.nn.l2_normalize(new_lead_embedding, axis=1)
    sales_rep_embeddings_normalized = tf.nn.l2_normalize(sales_rep_embeddings, axis=1)
    cosine_similarities = tf.linalg.matmul(new_lead_embedding_normalized, sales_rep_embeddings_normalized, transpose_b=True)
    sorted_indices = tf.argsort(cosine_similarities, direction='DESCENDING').numpy().flatten()

    top_recommendations = []
    general_recommendations = []
    top_positions_filled = 0

    for idx in sorted_indices:
        sales_rep_id = sales_rep_details.iloc[idx]['SalesRepID']
        current_lead_count = lead_count_dict.get(sales_rep_id, 0)
        sales_rep_data = {
            'SalesRepID': sales_rep_id,
            'Department': sales_rep_details.iloc[idx]['Department'],
            'years_of_experience': sales_rep_details.iloc[idx]['YearsOfExperience'],
            'Similarity_Score': cosine_similarities.numpy().flatten()[idx],
            'LeadCount': current_lead_count
        }
        
        if top_positions_filled < top_k:
            if current_lead_count <= threshold:
                top_recommendations.append(sales_rep_data)
                top_positions_filled += 1
            else:
                continue
        else:
            general_recommendations.append(sales_rep_data)

        if len(top_recommendations) + len(general_recommendations) >= top_k:
            break

    final_recommendations = top_recommendations + general_recommendations[:top_k - len(top_recommendations)]

    return pd.DataFrame(final_recommendations)

def collect_user_feedback(recommended_sales_reps):
    st.subheader("Provide Feedback for Recommended Sales Reps (Optional)")
    
    # Initialize feedback_options in session state if it doesn't exist
    if 'feedback_options' not in st.session_state:
        st.session_state.feedback_options = {}

    # Assuming top 3 sales reps are recommended
    if len(recommended_sales_reps) >= 3:
        for i in range(3):
            row = recommended_sales_reps.iloc[i]
            st.write(f"SalesRepID: {row['SalesRepID']}, Department: {row['Department']}, LeadCount: {row['LeadCount']}")
            
            key = f"feedback_{row['SalesRepID']}"
            
            # Use the existing selection if available, otherwise default to None
            current_selection = st.session_state.feedback_options.get(i, None)
            index = 0 if current_selection == 'Yes' else 1 if current_selection == 'No' else 2
            
            feedback = st.radio(
                f"Is SalesRepID {row['SalesRepID']} a good recommendation?",
                options=['Yes', 'No', 'Skip'],
                key=key,
                index=index
            )
            
            # Update the feedback_options in session_state
            if feedback != 'Skip':
                st.session_state.feedback_options[i] = feedback
            elif i in st.session_state.feedback_options:
                del st.session_state.feedback_options[i]

    return st.session_state.feedback_options


# Add this function to handle applying feedback
def apply_feedback(feedback_options):
    feedback_dict = {}
    for i, feedback in feedback_options.items():
        if feedback != 'Skip':
            feedback_dict[i] = 1 if feedback == 'Yes' else 0
    return feedback_dict

def automate_feedback_and_update_gradients(new_lead, user_feedback, recommended_sales_reps, model, ohe_leads, scaler_leads, sales_rep_data, ohe_sales_reps, scaler_sales_reps):
    new_lead_df = pd.DataFrame([new_lead])
    new_lead_categorical = ohe_leads.transform(new_lead_df[['Source', 'Stage']])
    new_lead_numerical = scaler_leads.transform(new_lead_df[['Headcount', 'AnnualRevenue']])
    new_lead_combined = np.hstack([new_lead_numerical, new_lead_categorical])
    new_lead_combined_tensor = tf.convert_to_tensor(new_lead_combined, dtype=tf.float32)

    for rep_idx, feedback in user_feedback.items():
        if feedback is not None: 
            sales_rep_id = recommended_sales_reps.iloc[rep_idx]['SalesRepID']
            sales_rep_row = sales_rep_data[sales_rep_data['SalesRepID'] == sales_rep_id]

            sales_rep_categorical = ohe_sales_reps.transform(sales_rep_row[['Department', 'SalesRepID', 'avg_headcount_bin', 'avg_revenue_bin']])
            sales_rep_numerical = scaler_sales_reps.transform(sales_rep_row[['YearsOfExperience', 'avg_stage_frequency', 'stage_frequency_ratio']])

            sales_rep_combined = np.hstack([sales_rep_numerical, sales_rep_categorical])
            sales_rep_combined_tensor = tf.convert_to_tensor(sales_rep_combined, dtype=tf.float32)

            with tf.GradientTape() as tape:
                cosine_similarity = model((new_lead_combined_tensor, sales_rep_combined_tensor))

                mse_loss = tf.keras.losses.MeanSquaredError()
                loss = mse_loss(tf.convert_to_tensor([[feedback]], dtype=tf.float32), cosine_similarity)

            gradients = tape.gradient(loss, model.trainable_variables)
            model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))

            st.write(f"Updated model for SalesRepID {sales_rep_id} with feedback: {feedback}")

def display_recommendations(new_lead, model, ohe_leads, scaler_leads, sales_rep_embeddings, sales_rep, lead_count_dict):
    top_3_sales_reps = recommend_sales_reps_for_new_lead(
        new_lead, 
        model, 
        ohe_leads, 
        scaler_leads, 
        sales_rep_embeddings,
        sales_rep,  
        lead_count_dict,  
        threshold=3,  
        top_k=3  
    )
    print("Recommended SalesRepIDs:", top_3_sales_reps['SalesRepID'].unique())

    st.header('Top 3 Recommended Sales Reps')
    st.write(top_3_sales_reps)
    return top_3_sales_reps

def transform_data_with_partial_journeys(df):
    transformed_data = []
    
    for deal_id, group in df.groupby("DealID"):
        # Create Stage_Group to identify consecutive identical stages

        group = group.sort_values("Timestamp").reset_index(drop=True)
        group['Stage_Group'] = (group['Stage'] != group['Stage'].shift()).cumsum()
        
        # Aggregate grouped stages
        grouped_stages = group.groupby('Stage_Group').agg({
            'Stage': 'first',
            'Timestamp': ['first', 'last'],
            'StageProbability': 'last',
            'SalesRepID': lambda x: list(x)
        }).reset_index()
        
        # Rename columns for clarity
        grouped_stages.columns = ['Stage_Group', 'Stage', 'Start_Time', 'End_Time', 'StageProbability', 'SalesReps']
        grouped_stages['StageDuration'] = (grouped_stages['End_Time'] - grouped_stages['Start_Time']).dt.days

        # Generate partial journeys
        for i in range(1, len(grouped_stages)+1):  # Include all stages
            partial_group = grouped_stages.iloc[:i]
            
            # Stage Sequence (only stages completed so far)
            stage_sequence = ",".join(partial_group["Stage"].tolist())
            
            # Calculate total duration from start to current stage end
            total_stage_duration = (partial_group['End_Time'].iloc[-1] - grouped_stages['Start_Time'].iloc[0]).days

            # Get all stages up to this point in original data
            current_end_time = partial_group['End_Time'].iloc[-1]
            original_stages_to_point = group[group['Timestamp'] <= current_end_time]
            
            # Number of Stages (from original data to maintain actual count)
            num_stages = len(original_stages_to_point)
            
            # Number of Unique Stages
            num_unique_stages = len(original_stages_to_point["Stage"].unique())
            
            # Average Stage Count per Unique Stage
            stage_counts = original_stages_to_point.groupby("Stage").size()
            avg_stage_count = stage_counts.mean()
            
            # Average Stage Duration
            avg_stage_duration = total_stage_duration / num_stages if num_stages > 0 else 0
            
            # Number of Unique Sales Reps (flatten the list of sales reps)
            sales_reps = [rep for reps in partial_group['SalesReps'] for rep in reps]
            num_unique_sales_reps = len(set(sales_reps))
            
            # Stage Probabilities (use the last stage's probability)
            last_stage_probability = partial_group["StageProbability"].iloc[-1]
            
            # Final Outcome (use the final outcome of the deal)
            # final_outcome = group["Stage"].iloc[-1]
            
            # Append augmented data
            transformed_data.append({
                "DealID": deal_id,
                "StageSequence": stage_sequence,
                "TotalStageDuration": total_stage_duration,
                # "RemainingDaysToClose": remaining_days_to_close,
                "NumberOfStages": num_stages,
                "NumberOfUniqueStages": num_unique_stages,
                "AvgStageCount": round(avg_stage_count, 2),
                "AverageStageDuration": round(avg_stage_duration, 2),
                "NumberOfUniqueSalesReps": num_unique_sales_reps,
                "StageProbabilities": round(last_stage_probability, 2),
                # "FinalOutcome": final_outcome
            })
    
    # Convert to DataFrame and remove duplicates
    transformed_df = pd.DataFrame(transformed_data)
    transformed_df = transformed_df.drop_duplicates(subset=["DealID", "StageSequence"]).reset_index(drop=True)

    return transformed_df

def calculate_deal_insights(deals_df, ref_deals, selected_deal_id):
    """
    Calculate meaningful insights for a specific deal.
    """
    deal_stages = deals_df[deals_df['DealID'] == selected_deal_id].sort_values('Timestamp')

    # Calculate stage durations for the selected deal
    def calculate_stage_durations(deal_stages):
        deal_stages['Timestamp'] = pd.to_datetime(deal_stages['Timestamp'])
        stage_durations = []
        
        unique_stages = deal_stages['Stage'].unique()
        
        for stage in unique_stages:
            stage_data = deal_stages[deal_stages['Stage'] == stage]
            
            if len(stage_data) > 0:
                stage_end = stage_data['Timestamp'].max()
                prev_stages = deal_stages[
                    (deal_stages['Timestamp'] < stage_data['Timestamp'].min()) &
                    (deal_stages['Stage'] != stage)
                ]
                
                if len(prev_stages) > 0:
                    stage_start = prev_stages['Timestamp'].max()
                else:
                    stage_start = stage_data['Timestamp'].min()

                duration = (stage_end - stage_start).days
                
                stage_durations.append({
                    'Stage': stage,
                    'Duration': duration,
                    'Start_Date': stage_start,
                    'End_Date': stage_end
                })
        
        return pd.DataFrame(stage_durations)
    
    current_stage_durations = calculate_stage_durations(deal_stages)

    # Calculate historical stage durations
    def calculate_historical_stage_durations(ref_deals):
        ref_deals['Timestamp'] = pd.to_datetime(ref_deals['Timestamp'])
        ref_deals = ref_deals.sort_values(['DealID', 'Timestamp'])

        closed_won_deal_ids = ref_deals.groupby('DealID').apply(
            lambda df: df.iloc[-1]['Stage'] == 'Closed Won'
        ).reset_index()
        
        closed_won_deal_ids = closed_won_deal_ids[closed_won_deal_ids[0]]['DealID']
        ref_deals = ref_deals[ref_deals['DealID'].isin(closed_won_deal_ids)]
    
        
        all_deal_durations = []
        
        for deal_id, deal_group in ref_deals.groupby('DealID'):
            stage_durations = []
            unique_stages = deal_group['Stage'].unique()
            
            for stage in unique_stages:
                stage_data = deal_group[deal_group['Stage'] == stage]
                
                if len(stage_data) > 0:
                    stage_end = stage_data['Timestamp'].max()
                    
                    prev_stages = deal_group[
                        (deal_group['Timestamp'] < stage_data['Timestamp'].min()) &
                        (deal_group['Stage'] != stage)
                    ]
                    
                    if len(prev_stages) > 0:
                        stage_start = prev_stages['Timestamp'].max()
                    else:
                        stage_start = stage_data['Timestamp'].min()
                    
                    duration = (stage_end - stage_start).days
                    
                    stage_durations.append({
                        'DealID': deal_id,
                        'Stage': stage,
                        'Duration': duration,
                        'Start_Date': stage_start,
                        'End_Date': stage_end
                    })
            
            all_deal_durations.extend(stage_durations)
        
        all_durations_df = pd.DataFrame(all_deal_durations)
        
        historical_avg_durations = all_durations_df.groupby('Stage').agg({
            'Duration': ['mean', 'std', 'count']
        }).reset_index()
        
        historical_avg_durations.columns = ['Stage', 'Avg_Historical_Duration', 'Std_Duration', 'Deal_Count']
        
        numeric_columns = ['Avg_Historical_Duration', 'Std_Duration']
        historical_avg_durations[numeric_columns] = historical_avg_durations[numeric_columns].round(1)
        
        return historical_avg_durations
    
    historical_avg_durations = calculate_historical_stage_durations(ref_deals)
    stage_duration_comparison = current_stage_durations.merge(
        historical_avg_durations,
        on='Stage',
        how='left'
    )
    
    stage_duration_comparison['Duration_Difference'] = (
        stage_duration_comparison['Duration'] - 
        stage_duration_comparison['Avg_Historical_Duration']
    )
    stage_duration_comparison['Duration_Percentage'] = (
        stage_duration_comparison['Duration'] / 
        stage_duration_comparison['Avg_Historical_Duration'] * 100
    )

    def calculate_rep_win_rates(ref_deals, deal_stages):
        """
        Calculate win rates for all sales reps involved in the input deal journey.
        
        Parameters:
        ref_deals (pd.DataFrame): Reference deals data with 'DealID', 'SalesRepID', and 'Stage'.
        deal_stages (pd.DataFrame): Stages of the input deal journey with 'SalesRepID'.
        
        Returns:
        dict: A dictionary mapping each sales rep to their win rate.
        """
        # Get all unique sales reps involved in the input deal journey
        sales_reps_in_deal = deal_stages['SalesRepID'].unique()
        
        # Filter reference deals to include only closed won deals
        ref_deals['Timestamp'] = pd.to_datetime(ref_deals['Timestamp'])
        ref_deals = ref_deals.sort_values(['DealID', 'Timestamp'])
        
        # Identify closed won deals
        closed_won_deal_ids = ref_deals.groupby('DealID').apply(
            lambda df: df.iloc[-1]['Stage'] == 'Closed Won'
        ).reset_index()
        closed_won_deal_ids = closed_won_deal_ids[closed_won_deal_ids[0]]['DealID']
        closed_won_deals = ref_deals[ref_deals['DealID'].isin(closed_won_deal_ids)]
        
        # Calculate win rates for each sales rep
        rep_win_rates = {}
        
        for sales_rep in sales_reps_in_deal:
            # Total occurrences: deals where the sales rep was involved at least once
            total_occurrences = ref_deals[ref_deals['SalesRepID'] == sales_rep]['DealID'].nunique()
            
            # Closed won occurrences: deals where the sales rep was involved and the deal ended in "Closed Won"
            closed_won_occurrences = closed_won_deals[closed_won_deals['SalesRepID'] == sales_rep]['DealID'].nunique()
            
            # Calculate win rate
            if total_occurrences > 0:
                win_rate = closed_won_occurrences / total_occurrences
            else:
                win_rate = 0  # If the sales rep has no recorded deals
            
            rep_win_rates[sales_rep] = win_rate
        
        return rep_win_rates

    rep_win_rate = calculate_rep_win_rates(ref_deals, deal_stages)
    
    return {
        'stage_duration_comparison': stage_duration_comparison,
        'rep_win_rate': rep_win_rate,
    }

def compare_product_durations(implementation_df, predicted_product_category, predicted_duration):
    """
    Compare predicted duration with average durations by product category
    
    Parameters:
    implementation_df: DataFrame with implementation data
    predicted_product_category: Category of the product being predicted (string or Series)
    predicted_duration: Predicted duration for the new implementation
    """
    # Calculate average durations by product
    avg_duration_by_product = implementation_df.groupby('product_category')['total_duration'].mean().reset_index()
    avg_duration_by_product = avg_duration_by_product.rename(columns={'total_duration': 'Average Total Duration'})
    
    # Extract single value if predicted_product_category is a Series
    if isinstance(predicted_product_category, pd.Series):
        predicted_product_category = predicted_product_category.iloc[0]
    
    # Create figure
    plt.figure(figsize=(12, 6))
    
    # Create bar plot
    ax = sns.barplot(x='product_category', 
                     y='Average Total Duration',
                     data=avg_duration_by_product,
                     alpha=0.7)
    
    # Add line for predicted duration
    plt.axhline(y=predicted_duration, 
                color='red', 
                linestyle='--', 
                label=f'Predicted Duration: {predicted_duration:.1f} days')
    
    # Highlight the predicted product's average
    predicted_idx = avg_duration_by_product[avg_duration_by_product['product_category'] == predicted_product_category].index
    if len(predicted_idx) > 0:
        current_avg = avg_duration_by_product.loc[predicted_idx[0], 'Average Total Duration']
        plt.bar(predicted_idx[0], current_avg, 
                color='lightblue', 
                label='Current Product Category')
    
    # Customize plot
    plt.title('Predicted Duration vs Average Product Implementation Durations', pad=20)
    plt.xlabel('Product Category')
    plt.ylabel('Duration (days)')
    
    # Rotate x-axis labels
    plt.xticks(rotation=45, ha='right')
    
    # Add legend
    plt.legend()
    
    # Add comparison statistics
    if len(predicted_idx) > 0:
        stats_text = (
            f'Predicted Duration: {predicted_duration:.1f} days\n'
            f'Category Average: {current_avg:.1f} days\n'
            f'Difference: {(current_avg - predicted_duration):.1f} days\n'
            f'% Difference: {(abs(predicted_duration - current_avg)/current_avg*100):.1f}%'
        )
        
        plt.text(0.02, 0.98, stats_text,
                transform=plt.gca().transAxes,
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'),
                verticalalignment='top')
    
    # Adjust layout
    plt.tight_layout()
    
    # Create summary DataFrame
    summary_df = avg_duration_by_product.copy()
    summary_df['Difference from Prediction'] = summary_df['Average Total Duration'] - predicted_duration 
    summary_df['% Difference'] = (abs(summary_df['Difference from Prediction']) / summary_df['Average Total Duration'] * 100).round(1)
    
    return plt.gcf(), summary_df

def analyze_stage_durations(implementation_df, predicted_product_category, predicted_total_duration):
    # Calculate stage percentages for each product category
    stage_percentages = implementation_df.groupby(['product_category', 'stage'])['stage_duration'].sum().reset_index()
    total_durations = implementation_df.groupby('product_category')['stage_duration'].sum().reset_index()
    
    # Merge to get total durations
    stage_percentages = stage_percentages.merge(total_durations, 
                                              on='product_category', 
                                              suffixes=('_stage', '_total'))
    
    # Calculate percentages
    stage_percentages['percentage'] = (stage_percentages['stage_duration_stage'] / 
                                     stage_percentages['stage_duration_total'] * 100)
    
    # Filter for predicted product category
    product_stages = stage_percentages[stage_percentages['product_category'] == predicted_product_category].copy()
    
    # Calculate predicted days for each stage
    product_stages['predicted_days'] = (predicted_total_duration * product_stages['percentage'] / 100).round(1)
    
    # Create color mapping for stages
    colors = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A', '#19D3F3']
    
    # Create interactive pie chart
    fig = go.Figure(data=[go.Pie(
        labels=[f"{stage}<br>{days:.1f} days" 
                for stage, days in zip(product_stages['stage'], 
                                     product_stages['predicted_days'])],
        values=product_stages['predicted_days'],
        hole=.3,
        marker_colors=colors
    )])
    
    # Update layout
    fig.update_layout(
        title={
            'text': f'Implementation Stage Duration Breakdown<br>Total: {predicted_total_duration:.1f} days',
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top'
        },
        showlegend=True,
        legend={
            'title': 'Click to Enable/Disable Stages',
            'orientation': 'h',
            'yanchor': 'bottom',
            'y': -0.7,
            'xanchor': 'center',
            'x': 0.5
        },
        annotations=[
            dict(
                text='Click legend entries<br>to enable/disable stages',
                x=0.5,
                y=-0.3,
                showarrow=False,
                font=dict(size=10)
            )
        ]
    )
    
    # Create summary DataFrame
    summary_df = product_stages[['stage', 'percentage', 'predicted_days']].copy()
    summary_df = summary_df.sort_values('predicted_days', ascending=False)
    
    return fig, summary_df

def calculate_implementation_complexity(deal_data, historical_data):
    # Initialize weights for different factors
    weights = {
        'scale_factor': 0.2,         # Company size and revenue
        'industry_factor': 0.15,     # Industry complexity
        'duration_factor': 0.25,     # Implementation duration vs average
        'experience_factor': 0.15,   # Sales rep experience impact
        'headcount_factor': 0.15,    # Organization size complexity
        'stage_factor': 0.10         # Implementation stage complexity
    }
    
    # Filter historical data for the same product category
    product_category = deal_data['product_category'].iloc[0]
    category_data = historical_data[
        historical_data['product_category'] == product_category
    ]
    
    # 1. Calculate scale factor based on company_scale and revenue
    scale_mapping = {'Small': 0.3, 'Medium': 0.6, 'Enterprise': 1.0}
    revenue_score = min(deal_data['annual_revenue'].iloc[0] / 500000000, 1.0)
    scale_factor = (
        scale_mapping[deal_data['company_scale'].iloc[0]] * 0.6 +
        revenue_score * 0.4
    ) * 100
    
    # 2. Calculate industry complexity
    industry_complexity = {
        'Technology': 0.8,
        'Finance': 1.0,
        'Healthcare': 0.9,
        'Manufacturing': 0.7,
        'Retail': 0.6
    }
    industry_factor = industry_complexity[deal_data['industry'].iloc[0]] * 100
    
    # 3. Calculate duration complexity
    avg_duration = category_data['stage_duration'].mean()
    duration_ratio = deal_data['stage_duration'].iloc[0] / avg_duration
    duration_factor = min(duration_ratio * 50, 100)  # Cap at 100
    
    # 4. Calculate experience impact (inverse relationship)
    max_experience = 20
    experience_ratio = deal_data['sales_rep_experience'].iloc[0] / max_experience
    experience_factor = (1 - experience_ratio) * 100  # Less experience = higher complexity
    
    # 5. Calculate headcount complexity
    headcount_ratio = min(deal_data['headcount'].iloc[0] / 5000, 1.0)
    headcount_factor = headcount_ratio * 100
    
    # 6. Calculate stage complexity
    stage_complexity = {
        'Planning & Kickoff': 0.4,
        'Configuration & Customization': 0.8,
        'Integration': 1.0,
        'Testing & Validation': 0.7,
        'Training & Handover': 0.6,
        'Go-Live & Support': 0.5
    }
    stage_factor = stage_complexity[deal_data['stage'].iloc[0]] * 100
    
    # Calculate weighted average for final complexity score
    factors = {
        'scale_factor': scale_factor,
        'industry_factor': industry_factor,
        'duration_factor': duration_factor,
        'experience_factor': experience_factor,
        'headcount_factor': headcount_factor,
        'stage_factor': stage_factor
    }
    
    complexity_score = sum(
        factors[factor] * weight 
        for factor, weight in weights.items()
    )
    
    # Create factor breakdown
    factor_breakdown = {
        factor: {
            'score': factors[factor],
            'weight': weights[factor],
            'contribution': factors[factor] * weights[factor]
        }
        for factor in factors
    }
    
    return complexity_score, factor_breakdown

def display_complexity_analysis(complexity_score, factor_breakdown):
    """
    Display complexity analysis in Streamlit with visualizations
    """
    st.subheader("Implementation Complexity Analysis")
    
    if complexity_score >= 80:
        st.error(f"High Complexity Score: {complexity_score:.1f}/100")
    elif complexity_score >= 60:
        st.warning(f"Medium Complexity Score: {complexity_score:.1f}/100")
    else:
        st.success(f"Low Complexity Score: {complexity_score:.1f}/100")
    
    fig = go.Figure()
    
    factors = []
    contributions = []
    
    for factor, details in factor_breakdown.items():
        factors.append(factor.replace('_factor', '').title())
        contributions.append(details['contribution'])
    
    fig.add_trace(go.Bar(
        x=factors,
        y=contributions,
        text=[f"{x:.1f}" for x in contributions],
        textposition='auto',
    ))
    
    fig.update_layout(
        title="Complexity Factor Breakdown",
        xaxis_title="Factors",
        yaxis_title="Contribution to Complexity Score",
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Display detailed breakdown
    st.subheader("Detailed Factor Analysis")
    
    # Convert breakdown to DataFrame for better display
    breakdown_df = pd.DataFrame([
        {
            'Factor': factor.replace('_factor', '').title(),
            'Raw Score': details['score'],
            'Weight': details['weight'],
            'Contribution': details['contribution']
        }
        for factor, details in factor_breakdown.items()
    ])
    
    st.dataframe(breakdown_df.style.format({
        'Raw Score': '{:.1f}',
        'Weight': '{:.2f}',
        'Contribution': '{:.1f}'
    }))

def generate_requirements_sales_rep_rec():
    html = """
    <div style="
        border-radius: 12px;
        padding: 15px;
        background-color: #2b2b2b; 
        border-left: 5px solid #555;
        color: #d1d1d1;
        font-family: Arial, sans-serif;">

        <ul style="list-style: none; padding: 0; font-size: 15px">
            <li style="font-size: 15px"><b>📁 Deals Module:</b>
                <ul style="margin: 4px 0 12px 16px; padding: 0;">
                    <li> Deal ID</li>
                    <li> Timestamp</li>
                    <li> Stage</li>
                    <li> Stage Probability</li>
                    <li> Activity</li>
                    <li> Activity Context</li>
                </ul>
            </li>

            <li style="font-size: 15px"><b>👨‍💼 Sales Rep Module:</b>
                <ul style="margin: 4px 0 12px 16px; padding: 0;">
                    <li> Sales Rep ID</li>
                    <li> Years of Experience</li>
                    <li> Department</li>
                </ul>
            </li>

            <li style="font-size: 15px"><b>🏢 Account Module:</b>
                <ul style="margin: 4px 0 0 16px; padding: 0;">
                    <li> Account ID</li>
                    <li> Headcount</li>
                    <li> Annual Revenue</li>
                    <li> Account Source</li>
                </ul>
            </li>
        </ul>
    </div>
    """
    
    components.html(html, height=500, scrolling=True)


def generate_requirements_deal_closure():
    html = """
    <div style="
        border-radius: 12px;
        padding: 15px;
        background-color: #2b2b2b; 
        border-left: 5px solid #555;
        color: #d1d1d1;
        font-family: Arial, sans-serif;">

        <ul style="list-style: none; padding: 0; font-size: 15px">
            <li style="font-size: 15px"><b>📁 Deals Module:</b>
                <ul style="margin: 4px 0 12px 16px; padding: 0;">
                    <li> Deal ID</li>
                    <li> Timestamp</li>
                    <li> Stage</li>
                    <li> Stage Probability</li>
                    <li> Activity</li>
                    <li> Activity Context</li>
                </ul>
            </li>

            <li style="font-size: 15px"><b>👨‍💼 Sales Rep Module:</b>
                <ul style="margin: 4px 0 12px 16px; padding: 0;">
                    <li> Sales Rep ID</li>
                    <li> Years of Experience</li>
                    <li> Department</li>
                </ul>
            </li>

            <li style="font-size: 15px"><b>🏢 Account Module:</b>
                <ul style="margin: 4px 0 0 16px; padding: 0;">
                    <li> Account ID</li>
                    <li> Headcount</li>
                    <li> Annual Revenue</li>
                    <li> Account Source</li>
                </ul>
            </li>
        </ul>
    </div>
    """
    
    components.html(html, height=500, scrolling=True)

def generate_requirements_implementation():
    html = """
    <div style="
        border-radius: 12px;
        padding: 15px;
        background-color: #2b2b2b; 
        border-left: 5px solid #555;
        color: #d1d1d1;
        font-family: Arial, sans-serif;">

        <ul style="list-style: none; padding: 0; font-size: 15px">
            <li style="font-size: 15px"><b>📁 Deals Module:</b>
                <ul style="margin: 4px 0 12px 16px; padding: 0;">
                    <li> Deal ID</li>
                    <li> Timestamp</li>
                    <li> Stage</li>
                    <li> Stage Probability</li>
                    <li> Activity</li>
                    <li> Activity Context</li>
                </ul>
            </li>

            <li style="font-size: 15px"><b>👨‍💼 Sales Rep Module:</b>
                <ul style="margin: 4px 0 12px 16px; padding: 0;">
                    <li> Sales Rep ID</li>
                    <li> Years of Experience</li>
                    <li> Department</li>
                </ul>
            </li>

            <li style="font-size: 15px"><b>🏢 Account Module:</b>
                <ul style="margin: 4px 0 12px 16px; padding: 0;">
                    <li> Account ID</li>
                    <li> Headcount</li>
                    <li> Annual Revenue</li>
                    <li> Account Source</li>
                </ul>
            </li>

            <li style="font-size: 15px"><b>💻 Product Module:</b>
                <ul style="margin: 4px 0 0 16px; padding: 0;">
                    <li> Product ID</li>
                    <li> Product Category</li>
                    <li> Product Details</li>
                </ul>
            </li>
        </ul>

    </div>
    """
    
    components.html(html, height=500, scrolling=True)

def filter_available_sales_reps(sales_rep_info, deal_threshold=5):
    filtered_sales_rep_dict = {
        rep_id: info for rep_id, info in sales_rep_info.items() if info["deal_count"] <= deal_threshold
    }
    return filtered_sales_rep_dict


def calculate_similarity(attributes1, attributes2, similarity_fields):
    similarity_score = 0
    for field in similarity_fields:
        if field in attributes1 and field in attributes2:
            value1 = attributes1[field]
            value2 = attributes2[field]
            if isinstance(value1, (int, float)) and isinstance(value2, (int, float)):
                similarity_score += 1 - abs(value1 - value2) / max(value1, value2) if max(value1,
                                                                                            value2) != 0 else 1
            elif isinstance(value1, str) and isinstance(value2, str):
                similarity_score += 1 if get_close_matches(value1, [value2], n=1, cutoff=0.6) else 0

    return similarity_score

def find_most_similar_sales_rep(input_record, implementation_df, filtered_sales_rep_dict, similarity_fields):
    # Filter implementation_df to only include sales reps in the filtered dictionary
    filtered_df = implementation_df[implementation_df["sales_rep_id"].isin(filtered_sales_rep_dict.keys())]

    best_match = None
    best_score = -1
    
    # Iterate over filtered records to find the most similar sales rep
    for _, row in filtered_df.iterrows():
        row_attributes = row.to_dict()
        similarity = calculate_similarity(input_record, row_attributes, similarity_fields)
        
        if similarity > best_score:
            best_score = similarity
            best_match = {
                "sales_rep_id": row["sales_rep_id"],
                "sales_rep_name": filtered_sales_rep_dict.get(row["sales_rep_id"], {}).get("sales_rep_name", "Unknown"),
                "sales_rep_experience": row["sales_rep_experience"],
                "sales_rep_department": row["sales_rep_department"],
                "similarity_score": best_score
            }

    return best_match


task = st.selectbox("Select Task:", ["Get Deal Closure remaining days", "Implementation Duration Prediction", "Sales Rep Recommendation"])

if task == "Sales Rep Recommendation":
    
    st.subheader("Required Modules")
    generate_requirements_sales_rep_rec()

    st.header('Enter New Lead Information')
    source = st.selectbox("Select Source:", ['Web Form', 'Trade Show', 'Referral'])
    stage = st.selectbox("Select Stage:", ['Qualification', 'Value Proposition', 'Proposal/Price Quote ', 'Negotiation/Review'])
    headcount = st.number_input("Headcount (10 - 1000):", min_value=10, max_value=1000)
    annual_revenue = st.number_input("Annual Revenue (1,000,000 - 50,000,000):", min_value=1000000, max_value=50000000)

    new_lead = {
        'Source': source,
        'Stage': stage,
        'Headcount': headcount,
        'AnnualRevenue': annual_revenue
    }
    if 'top_3_sales_reps' not in st.session_state:
        st.session_state.top_3_sales_reps = None
    if 'feedback_collected' not in st.session_state:
        st.session_state.feedback_collected = False
    if st.button('Recommend Sales Reps'):
        st.session_state.top_3_sales_reps = display_recommendations(
            new_lead, 
            sales_rep_model, 
            ohe_leads, 
            scaler_leads, 
            sales_rep_embeddings,
            sales_rep,  
            lead_count_dict
        )
    if st.session_state.top_3_sales_reps is not None:
        # if st.button('Provide Feedback'):
        st.subheader("Feedback Section")
        st.session_state.feedback_collected = True
        if st.session_state.feedback_collected:
            user_feedback = collect_user_feedback(st.session_state.top_3_sales_reps)
            if st.button('Apply Feedback'):
                feedback_dict = apply_feedback(user_feedback)
                print("feedback", apply_feedback(user_feedback))

                automate_feedback_and_update_gradients(
                    new_lead,               
                    feedback_dict,    
                    st.session_state.top_3_sales_reps,   
                    sales_rep_model,                  
                    ohe_leads, 
                    scaler_leads,
                    sales_rep,          
                    ohe_sales_reps,
                    scaler_sales_reps
                )
                sales_rep_features_ohe = ohe_sales_reps.transform(sales_rep[['Department', 'SalesRepID', 'avg_headcount_bin', 'avg_revenue_bin']])
                numerical_sales_rep_features = scaler_sales_reps.transform(sales_rep[['YearsOfExperience', 'avg_stage_frequency', 'stage_frequency_ratio']])
                sales_rep_features_combined = np.hstack([numerical_sales_rep_features, sales_rep_features_ohe])
                # print("sales_rep_embeddings", sales_rep_embeddings[0])
                sales_rep_embeddings_updated = sales_rep_model.sales_rep_embedding(sales_rep_features_combined)
                # print("sales_rep_embeddings_updated", sales_rep_embeddings_updated[0])
                st.subheader("Updated Recommendations")
                st.session_state.top_3_sales_reps = display_recommendations(
                    new_lead, 
                    sales_rep_model, 
                    ohe_leads, 
                    scaler_leads, 
                    sales_rep_embeddings_updated,
                    sales_rep,  
                    lead_count_dict
                )

elif task == "Implementation Duration Prediction":
    st.subheader("Required Modules")
    generate_requirements_implementation()
    st.header('Enter Deal Information for Implementation Duration Prediction')

    industry = st.selectbox("Industry:", ["Finance", "Healthcare", "Retail", "Manufacturing", "Technology"])
    company_scale = st.selectbox("Company Scale:", ['Small', 'Medium', 'Enterprise'])
    headcount = st.number_input("Headcount:", min_value=50, max_value=5000)
    annual_revenue = st.number_input("Annual Revenue:", min_value=5000, max_value=5000000)
    product_category = st.selectbox("Product Category:", ["Sales", "Marketing Automation", "Customer Support", "AI-Powered", "Supply Chain", "Enterprise"])
    product_details = st.text_input("Product Details:", value="Sales Solution 1")
    sales_rep_experience = st.number_input("Sales Rep Experience (Years):", min_value=5, max_value=20)
    sales_rep_department = st.selectbox("Sales Rep Department:", ["Sales", "Customer Success", "Technical Implementation", "Consulting"])
    stage = st.selectbox("Implementation Stage:", ["Planning & Kickoff", "Configuration & Customization", "Integration",
    "Testing & Validation", "Training & Handover", "Go-Live & Support"])    
    stage_duration = st.number_input("Stage Duration (Days):", min_value=1, max_value=365)

    new_deal = {
        'industry': industry,
        'company_scale': company_scale,
        'headcount': headcount,
        'annual_revenue': annual_revenue,
        'product_category': product_category,
        'product_details': product_details,
        'sales_rep_experience': sales_rep_experience,
        'sales_rep_department': sales_rep_department,
        'stage': stage,
        'stage_duration': stage_duration,
    }
    unique_sales_rep_ids = implementation_df["sales_rep_id"].unique()
    num_sales_reps = len(unique_sales_rep_ids)

    sales_rep_names = [
        "Alice Johnson", "Bob Smith", "Charlie Brown", "David Wilson",
        "Emma Thompson", "Frank White", "Grace Lee", "Henry Martin",
        "Isla Adams", "Jack Nelson", "Karen Carter", "Liam Scott",
        "Mia Roberts", "Noah King", "Olivia Perez", "Paul Walker",
        "Quinn Hughes", "Rachel Fisher", "Samuel Edwards", "Tina Hall",
        "Uma Stewart", "Victor Morgan", "Wendy Reed", "Xavier Patterson",
        "Yvonne Coleman", "Zachary Morris", "Aiden Russell", "Bella Ward",
        "Carter Powell", "Diana James", "Ethan Bryant", "Fiona Ellis",
        "George Dawson", "Hannah Mills", "Ian Chambers", "Julia Simmons",
        "Kevin Foster", "Laura Griffin", "Mason Turner", "Natalie Hayes",
        "Oscar Bennett", "Penny Price", "Ryan Brooks", "Sophia Collins"
    ]

    sales_rep_name_mapping = dict(zip(unique_sales_rep_ids, sales_rep_names[:num_sales_reps]))

    sales_rep_info = implementation_df.groupby("sales_rep_id").agg(
        deal_count=("deal_id", "nunique"),
        sales_rep_experience=("sales_rep_experience", "first"),
        sales_rep_department=("sales_rep_department", "first")
    ).to_dict(orient="index")

    for sales_rep_id in sales_rep_info.keys():
        sales_rep_info[sales_rep_id]["sales_rep_name"] = sales_rep_name_mapping[sales_rep_id]

    if st.button('Predict Implementation Duration'):

        available_sales_reps = filter_available_sales_reps(sales_rep_info, deal_threshold=2)

        # similarity_fields = ["sales_rep_experience", "sales_rep_department", "industry", "company_scale", "headcount", "annual_revenue", "product_category"]

        similarity_fields = ["sales_rep_experience", "sales_rep_department"]

        best_sales_rep = find_most_similar_sales_rep(new_deal, implementation_df, available_sales_reps, similarity_fields)

        new_deal_df = pd.DataFrame([new_deal])

        # Encode categorical features
        categorical_cols = ['sales_rep_department', 'industry', 'company_scale', 'product_category', 'product_details', 'stage']
        new_deal_categorical = np.column_stack([
            label_enc[col].transform(new_deal_df[[col]]).ravel() if col in label_enc else new_deal_df[col].values.ravel()
            for col in categorical_cols
        ])

        # Scale numerical features
        numerical_cols = ['sales_rep_experience', 'headcount', 'annual_revenue', 'stage_duration']
        new_deal_numerical = scaler_impl.transform(new_deal_df[numerical_cols])

        # Combine numerical & categorical features
        new_deal_combined = np.hstack([new_deal_numerical, new_deal_categorical])

        # Predict duration
        predicted_duration = implementation_duration_model.predict(new_deal_combined)[0]

        st.subheader(f'Predicted Implementation Duration: {round(predicted_duration)} days')

        fig, summary_df = compare_product_durations(
            implementation_df,
            new_deal_df['product_category'].iloc[0],
            predicted_duration
        )
        current_avg = summary_df[summary_df['product_category'] == new_deal_df['product_category'].iloc[0]]['Average Total Duration'].values[0]
        difference = predicted_duration - current_avg
        
        if difference > 0:
            st.warning(f"⚠️ The predicted duration is {difference:.1f} days longer than the historical average for {new_deal_df['product_category'].iloc[0]}")
        else:
            st.success(f"✅ The predicted duration is {abs(difference):.1f} days shorter than the historical average for {new_deal_df['product_category'].iloc[0]}")

        # Display the plot in Streamlit
        st.pyplot(fig)

        st.write(f"Total number of Sales Reps: {len(sales_rep_info)}")
        st.write(f"Available Sales Reps: {len(available_sales_reps)}")

        st.markdown(
            f"""
            <div style="
                border-radius: 15px;
                padding: 15px;
                background-color: #1e1e1e; 
                border-left: 6px solid #00C853;
                margin-bottom: 20px;
                color: #E0E0E0;
                font-family: Arial, sans-serif;">
                <h4 style="color: #81C784;">Most Suitable Sales Rep for Product Implementation</h4>
                <ul>
                    <li><b>🆔 Sales Rep:</b> {best_sales_rep["sales_rep_name"]}</li>
                    <li><b>👨‍💼 Experience:</b> {best_sales_rep["sales_rep_experience"]} years</li>
                    <li><b>🏢 Department:</b> {best_sales_rep["sales_rep_department"]}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Display summary table
        st.subheader("Duration Comparison Summary")
        st.dataframe(summary_df)

        fig, summary_df = analyze_stage_durations(
            implementation_df,
            new_deal_df['product_category'].iloc[0],
            predicted_duration
        )
        
        # Display the interactive pie chart
        st.plotly_chart(fig, use_container_width=True)
        
        # Display summary table
        st.subheader("Stage-wise Duration Breakdown")
        st.dataframe(summary_df.reset_index(drop=True).style.format({
            'percentage': '{:.1f}%',
            'predicted_days': '{:.1f}'
        }))
        
        # Add insights
        st.subheader("Implementation Insights")
        
        # Identify longest and shortest stages
        longest_stage = summary_df.iloc[0]
        shortest_stage = summary_df.iloc[-1]
        
        st.write(f"• Longest stage: **{longest_stage['stage']}** "
                f"({longest_stage['predicted_days']:.1f} days, {longest_stage['percentage']:.1f}% of total)")
        
        st.write(f"• Shortest stage: **{shortest_stage['stage']}** "
                f"({shortest_stage['predicted_days']:.1f} days, {shortest_stage['percentage']:.1f}% of total)")
        
        st.subheader("Implementation Complexity analysis")
        try:
            complexity_score, factor_breakdown = calculate_implementation_complexity(
                new_deal_df, 
                implementation_df
            )
            
            # Display complexity analysis
            display_complexity_analysis(complexity_score, factor_breakdown)
            
            # high_impact_factors = {
            #     factor: details['contribution']
            #     for factor, details in factor_breakdown.items()
            #     if details['contribution'] > 15  # Threshold for high impact
            # }
            
            # if high_impact_factors:
            #     st.subheader("Key Risk Factors")
            #     for factor, contribution in high_impact_factors.items():
            #         st.write(f"• **{factor.replace('_factor', '').title()}** "
            #                 f"contributes {contribution:.1f} points to complexity")
                            
        except Exception as e:
            st.error(f"Error calculating complexity score: {str(e)}")
            st.write("Please ensure all required data is provided correctly.")

elif task == "Get Deal Closure remaining days":
    st.subheader("Required Modules")
    generate_requirements_deal_closure()
    deals = pd.read_csv("deal_classification/sample_deals.csv")
    ref_deals = pd.read_csv("deal_classification/Activity_logs.csv")
    ref_deals["Timestamp"] = pd.to_datetime(ref_deals["Timestamp"])
    temp = deals
    # temp = temp.drop(columns=['Type'])
    deals["Stage"] = deals["Stage"].str.replace("Proposal/Price Quote ", "Proposal/Price Quote")
    ref_deals["Stage"] = ref_deals["Stage"].str.replace("Proposal/Price Quote ", "Proposal/Price Quote")

    deals["Timestamp"] = pd.to_datetime(deals["Timestamp"])
    deals = deals.sort_values(by=["DealID", "Timestamp"])

    # Transform the dataset
    transformed_df = transform_data_with_partial_journeys(deals)

    # Map DealID to Journey Numbers
    deal_ids = transformed_df["DealID"].unique()
    journey_mapping = {deal_id: f"Journey {i+1}" for i, deal_id in enumerate(deal_ids)}

    # Reverse mapping for easy lookup
    reverse_mapping = {v: k for k, v in journey_mapping.items()}

    sales_rep_mapping = {
        "10b49008-dd84-413d-b9f4-cb066a57b819": "Alice Johnson",
        "7d595986-e009-46e4-b009-7a5a056b668d": "Bob Smith",
        "48290c97-6900-438b-8d31-eeb96f933262": "Charlie Brown",
        "ecb3b7ed-ae32-4ac9-95ce-2cd623726109": "David Wilson",
        "136e0f08-70de-4aec-bc27-01cfead007e7": "Emma Thompson",
        "5b074f4f-f952-48ee-acfe-63b693c4b7f5": "Frank White",
        "210cd0da-75f4-4c50-b305-005acd23a7ff": "Grace Lee",
        "fa31fcb4-5593-444c-b410-a521b5e922a6": "Henry Martin",
        "c624f1a1-1d9a-49ba-a119-247fef5aa780": "Ivy Carter",
        "92afabb7-faca-4c83-b698-30f63fdaee7d": "Jack Robinson",
        "6614973a-2109-4383-8b96-8f46a3476727": "Karen Davis",
        "ca430b77-0688-4704-9feb-4feb1a1a2c27": "Leo Harris"
    }

    # Streamlit UI
    st.title("Deal Classification & Closure Prediction")
    
    selected_journey = st.selectbox("Select a Deal Journey", list(journey_mapping.values()))

    if selected_journey:
        selected_deal_id = reverse_mapping[selected_journey]

        journey_records = transformed_df[transformed_df["DealID"] == selected_deal_id]
        
        # Display all records for better understanding
        st.subheader(f"Details of {selected_journey}")
        st.dataframe(temp[(temp['DealID']==selected_deal_id)].reset_index(drop=True))

        journey_data = journey_records.drop(columns=['DealID']).iloc[-1]
        new_record_df = pd.DataFrame([journey_data])

        categorical_cols = ['StageSequence']
        numerical_cols = ['TotalStageDuration', 'NumberOfStages', 'NumberOfUniqueStages', 
                        'AvgStageCount', 'AverageStageDuration', 'NumberOfUniqueSalesReps', 'StageProbabilities']

        for col in categorical_cols:
            new_record_df[col] = label_encoder[col].transform(new_record_df[col])

        new_record_df[numerical_cols] = scaler.transform(new_record_df[numerical_cols])

        prediction = xgb_classifier.predict(new_record_df)
        predicted_class = target_encoder.inverse_transform(prediction.astype(int))

        predicted_prob = xgb_classifier.predict_proba(new_record_df)
        closing_probability = predicted_prob[:, 1]  
        predicted_percentage = closing_probability[0] * 100

        journey_data1 = pd.DataFrame([journey_data])

        for col in categorical_cols:
            journey_data1[col] = deal_closure_label_encoder[col].transform(journey_data1[col])
        journey_data1[numerical_cols] = deal_closure_scaler.transform(journey_data1[numerical_cols])

        closure_duration = int(deal_closure_model.predict(journey_data1))

        # Create two columns for better layout
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Prediction Outcome")
            if predicted_class[0] == "Closed Won":
                st.markdown(f"### Closed Won")
                st.markdown(f"""
                    This deal shows strong potential with a **{int(predicted_percentage)}%** likelihood of closing successfully.
                    Based on the current trajectory, we estimate it will take approximately **{closure_duration} days** to close.
                """)
            else:
                inverse_prob = int((1 - closing_probability[0]) * 100)
                st.markdown(f"### Closed Lost")
                st.markdown(f"""
                    Current indicators suggest a **{inverse_prob}%** chance this deal might not close successfully.
                    The estimated time to closure is **{closure_duration} days**.
                """)

        with col2:
            # Create a gauge chart for the probability
            if predicted_class[0] == "Closed Won":
                probability_to_show = predicted_percentage
                color = "green"
            else:
                probability_to_show = inverse_prob
                color = "red"

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability_to_show,
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': color},
                    'steps': [
                        {'range': [0, 33], 'color': "lightgray"},
                        {'range': [33, 66], 'color': "gray"},
                        {'range': [66, 100], 'color': "darkgray"}
                    ]
                }
            ))

            fig.update_layout(
                height=250,
                margin=dict(l=10, r=10, t=40, b=10),
                title_text="Confidence Score",
                title_x=0.5
            )

            st.plotly_chart(fig, use_container_width=True)

        # Calculate additional insights
        insights = calculate_deal_insights(temp, ref_deals, selected_deal_id)
        
        # Display stage duration comparison
        st.subheader("Stage Duration Analysis")
        
        comparison_df = insights['stage_duration_comparison']
        
        # Create a bar chart comparing current vs historical durations
        fig = go.Figure(data=[
            go.Bar(name='Current Duration', x=comparison_df['Stage'], y=comparison_df['Duration']),
            go.Bar(name='Historical Average', x=comparison_df['Stage'], y=comparison_df['Avg_Historical_Duration'])
        ])
        
        fig.update_layout(
            title='Current vs Historical Stage Duration',
            barmode='group',
            xaxis_title='Stage',
            yaxis_title='Duration (Days)',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Display insights about significant deviations
        st.subheader("Key Insights")

        st.markdown("### Duration Analysis")
        display_df = pd.DataFrame({
            'Stage': comparison_df['Stage'],
            'Current (Days)': comparison_df['Duration'].round(1),
            'Avg (Days)': comparison_df['Avg_Historical_Duration'].round(1),
            '% of Avg': comparison_df['Duration_Percentage'].round(1)
        })
        st.dataframe(display_df)
        
        st.markdown("### Stage Duration Alerts")
        for _, row in comparison_df.iterrows():
            if abs(row['Duration_Percentage'] - 100) > 20:  
                direction = "longer" if row['Duration_Percentage'] > 100 else "shorter"
                st.write(f"⚠️ {row['Stage']} is taking {abs(row['Duration_Percentage'] - 100):.1f}% {direction} than historical average")
    
        st.write("### Sales Reps Performance")
        for sales_rep, win_rate in insights['rep_win_rate'].items():
            sales_rep_name = sales_rep_mapping.get(sales_rep, "Unknown")
            st.write(f"- Sales Rep: {sales_rep_name} \n - Success Rate: {win_rate* 100:.1f} %")
