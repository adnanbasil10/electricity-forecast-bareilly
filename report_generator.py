"""
PDF report generation for forecasting results.
"""

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
import os

class ReportGenerator:
    """Generate comprehensive PDF reports."""
    
    def __init__(self):
        self.styles = getSampleStyleSheet()
    
    def generate_report(self, baseline_metrics, ridge_metrics, 
                       overlay_plot_path, horizon_plot_path, output_path):
        """Generate comprehensive PDF report."""
        
        # Create PDF document
        doc = SimpleDocTemplate(output_path, pagesize=letter)
        
        # Create custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=16,
            spaceAfter=30,
            alignment=1  # Center alignment
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=self.styles['Heading2'],
            fontSize=12,
            spaceAfter=12
        )
        
        # Build PDF content
        story = []
        
        # Title
        story.append(Paragraph("24-Hour Electricity Demand Forecasting Report", title_style))
        story.append(Paragraph("Bareilly, India - Fast Track Analysis", self.styles['Heading3']))
        story.append(Spacer(1, 20))
        
        # Executive Summary
        story.append(Paragraph("Executive Summary", heading_style))
        summary_text = f"""
        This report presents the results of a 24-hour electricity demand forecasting system for Bareilly, India. 
        The system uses Ridge Regression with temporal and lag features to predict hourly consumption patterns.
        
        Key Results:
        • Ridge Regression MAE: {ridge_metrics['MAE']} kWh
        • Baseline (Seasonal Naive) MAE: {baseline_metrics['MAE']} kWh
        • Training period: 7 days
        • Forecast horizon: 24 hours
        """
        story.append(Paragraph(summary_text, self.styles['Normal']))
        story.append(Spacer(1, 20))
        
        # Model Performance Table
        story.append(Paragraph("Model Performance", heading_style))
        table_data = [['Model', 'MAE (kWh)', 'WAPE (%)', 'sMAPE (%)']]
        table_data.append(['Seasonal Naive', str(baseline_metrics['MAE']), 
                          str(baseline_metrics['WAPE']), str(baseline_metrics['sMAPE'])])
        table_data.append(['Ridge Regression', str(ridge_metrics['MAE']), 
                          str(ridge_metrics['WAPE']), str(ridge_metrics['sMAPE'])])
        
        table = Table(table_data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(table)
        story.append(Spacer(1, 20))
        
        # Add forecast overlay plot
        story.append(Paragraph("Forecast Visualization", heading_style))
        if os.path.exists(overlay_plot_path):
            img = Image(overlay_plot_path, width=6*inch, height=3*inch)
            story.append(img)
            story.append(Spacer(1, 20))
        
        # Add horizon MAE plot
        story.append(Paragraph("Horizon-wise Error Analysis", heading_style))
        if os.path.exists(horizon_plot_path):
            img = Image(horizon_plot_path, width=6*inch, height=3*inch)
            story.append(img)
        
        # Page break for second page
        story.append(Spacer(1, 20))
        
        # Methodology
        story.append(Paragraph("Methodology", heading_style))
        methodology_text = """
        Data Processing:
        • 3-minute smart meter data aggregated to hourly consumption
        • Missing values handled with forward/backward fill
        • Outliers capped at the 99th percentile
        
        Feature Engineering:
        • Temporal features: hour (sin/cos), day of week, weekend indicator
        • Lag features: 1, 2, 3, and 24-hour lags
        • Rolling features: 24-hour rolling mean
        • Weather features: temperature and humidity (if available)
        
        Model Training:
        • Ridge Regression with L2 regularization (α=1.0)
        • Features scaled using StandardScaler
        • Training on last 7 days of historical data
        • Baseline: Seasonal Naive (same hour from previous day)
        
        Evaluation Metrics:
        • MAE: Mean Absolute Error (kWh)
        • WAPE: Weighted Absolute Percentage Error (%)
        • sMAPE: Symmetric Mean Absolute Percentage Error (%)
        """
        story.append(Paragraph(methodology_text, self.styles['Normal']))
        story.append(Spacer(1, 20))
        
        # Conclusions
        story.append(Paragraph("Conclusions", heading_style))
        improvement = ((baseline_metrics['MAE'] - ridge_metrics['MAE']) / baseline_metrics['MAE']) * 100
        conclusions_text = f"""
        The Ridge Regression model demonstrates {'superior' if ridge_metrics['MAE'] < baseline_metrics['MAE'] else 'comparable'} performance 
        compared to the Seasonal Naive baseline. The model successfully captures temporal patterns and 
        seasonal variations in electricity demand.
        
        Key Insights:
        • Ridge model MAE: {ridge_metrics['MAE']} kWh vs Baseline: {baseline_metrics['MAE']} kWh
        • Model improvement: {improvement:.1f}% over baseline
        • Model performance varies by forecast horizon
        
        Recommendations:
        • Monitor model performance over time
        • Consider ensemble methods for improved accuracy
        • Expand feature set with additional external variables
        • Implement automated retraining pipeline
        """
        story.append(Paragraph(conclusions_text, self.styles['Normal']))
        
        # Build PDF
        doc.build(story)
        print(f"📄 PDF report generated: {output_path}")
