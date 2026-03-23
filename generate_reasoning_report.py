#!/usr/bin/env python3
"""
Generate HTML report for reasoning benchmark results
"""

import json
import sys
import os
from datetime import datetime
from pathlib import Path


def generate_reasoning_html_report(io_file: str, output_file: str, model: str):
    """Generate HTML report for reasoning benchmark"""
    
    # Load detailed IO
    if not os.path.exists(io_file):
        print(f"Error: File not found: {io_file}")
        return
    
    with open(io_file, 'r') as f:
        data = json.load(f)
    
    detailed_io = data.get('detailed_io', [])
    category_accuracy = data.get('category_accuracy', {})
    
    if not detailed_io:
        print("No detailed IO data found")
        return
    
    # Group by category
    by_category = {}
    for io_item in detailed_io:
        cat = io_item.get('category', 'Unknown')
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append(io_item)
    
    # Calculate stats
    total_items = len(detailed_io)
    auto_evaluated = [io for io in detailed_io if io.get('is_correct') is not None]
    manual_review = [io for io in detailed_io if io.get('is_correct') is None]
    correct_count = sum(1 for io in auto_evaluated if io.get('is_correct') is True)
    incorrect_count = len(auto_evaluated) - correct_count
    auto_accuracy = (correct_count / len(auto_evaluated) * 100) if auto_evaluated else 0
    
    # Generate HTML
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Reasoning Benchmark Report - {model}</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1400px; margin: 0 auto; background: white; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); overflow: hidden; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 40px; }}
        .header h1 {{ margin: 0 0 10px 0; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 15px; margin-top: 20px; }}
        .stat-card {{ background: rgba(255,255,255,0.2); padding: 15px; border-radius: 8px; text-align: center; }}
        .stat-value {{ font-size: 2em; font-weight: bold; }}
        .stat-label {{ font-size: 0.9em; opacity: 0.9; }}
        .content {{ padding: 30px; }}
        .section {{ margin-bottom: 40px; }}
        .section h2 {{ color: #1e3c72; border-bottom: 3px solid #667eea; padding-bottom: 10px; margin-bottom: 20px; }}
        .category-section {{ background: #fafafa; border-radius: 8px; padding: 20px; margin-bottom: 20px; }}
        .category-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px; }}
        .category-title {{ font-size: 1.3em; font-weight: bold; color: #1e3c72; }}
        .category-stats {{ display: flex; gap: 15px; }}
        .stat-badge {{ padding: 5px 12px; border-radius: 4px; font-size: 0.85em; font-weight: 600; }}
        .stat-badge.correct {{ background: #d4edda; color: #155724; }}
        .stat-badge.incorrect {{ background: #f8d7da; color: #721c24; }}
        .stat-badge.manual {{ background: #fff3cd; color: #856404; }}
        .io-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 15px; }}
        .io-card {{ background: white; border: 1px solid #e0e0e0; border-radius: 8px; padding: 15px; }}
        .io-card.correct {{ border-left: 4px solid #28a745; }}
        .io-card.incorrect {{ border-left: 4px solid #dc3545; }}
        .io-card.manual {{ border-left: 4px solid #ffc107; }}
        .io-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; padding-bottom: 10px; border-bottom: 1px solid #f0f0f0; }}
        .io-id {{ font-weight: 600; color: #667eea; }}
        .io-metrics {{ display: flex; gap: 10px; font-size: 0.85em; }}
        .metric {{ background: #f8f9fa; padding: 3px 8px; border-radius: 3px; }}
        .io-content {{ margin-bottom: 10px; }}
        .io-label {{ font-weight: 600; margin-bottom: 5px; color: #333; }}
        .io-text {{ background: #f8f9fa; padding: 10px; border-radius: 4px; font-size: 0.9em; line-height: 1.5; white-space: pre-wrap; word-wrap: break-word; max-height: 150px; overflow-y: auto; }}
        .io-text.expected {{ background: #e8f5e9; }}
        .io-text.output {{ background: #e3f2fd; }}
        .io-text.extracted {{ background: #fff3e0; }}
        .evaluation {{ padding: 8px; border-radius: 4px; font-size: 0.85em; }}
        .evaluation.correct {{ background: #d4edda; color: #155724; }}
        .evaluation.incorrect {{ background: #f8d7da; color: #721c24; }}
        .evaluation.manual {{ background: #fff3cd; color: #856404; }}
        .filter-bar {{ display: flex; gap: 10px; margin-bottom: 20px; flex-wrap: wrap; }}
        .filter-btn {{ padding: 8px 16px; border: 1px solid #667eea; background: white; color: #667eea; border-radius: 6px; cursor: pointer; }}
        .filter-btn.active {{ background: #667eea; color: white; }}
        .filter-btn:hover {{ background: #667eea; color: white; }}
        .legend {{ display: flex; gap: 15px; margin-bottom: 20px; font-size: 0.9em; }}
        .legend-item {{ display: flex; align-items: center; gap: 5px; }}
        .legend-color {{ width: 16px; height: 16px; border-radius: 3px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🧠 Reasoning Benchmark Report</h1>
            <p>Model: <strong>{model}</strong> | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-value">{total_items}</div>
                    <div class="stat-label">Total Items</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{len(auto_evaluated)}</div>
                    <div class="stat-label">Auto-Evaluated</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{correct_count}</div>
                    <div class="stat-label">Correct</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{incorrect_count}</div>
                    <div class="stat-label">Incorrect</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{len(manual_review)}</div>
                    <div class="stat-label">Manual Review</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{auto_accuracy:.1f}%</div>
                    <div class="stat-label">Auto Accuracy</div>
                </div>
            </div>
        </div>
        
        <div class="content">
            <div class="section">
                <h2>📊 Overview</h2>
                <div class="legend">
                    <div class="legend-item">
                        <div class="legend-color" style="background: #28a745;"></div>
                        <span>Correct</span>
                    </div>
                    <div class="legend-item">
                        <div class="legend-color" style="background: #dc3545;"></div>
                        <span>Incorrect</span>
                    </div>
                    <div class="legend-item">
                        <div class="legend-color" style="background: #ffc107;"></div>
                        <span>Manual Review</span>
                    </div>
                </div>
                
                <div class="filter-bar">
                    <button class="filter-btn active" onclick="filterCategory('all')">All Categories</button>
"""
    
    # Add filter buttons for each category
    for cat in sorted(by_category.keys()):
        html_content += f'                    <button class="filter-btn" onclick="filterCategory(\'{cat}\')">{cat.replace("_", " ").title()}</button>\n'
    
    html_content += """
                    <button class="filter-btn" onclick="filterStatus('correct')">✅ Correct</button>
                    <button class="filter-btn" onclick="filterStatus('incorrect')">❌ Incorrect</button>
                    <button class="filter-btn" onclick="filterStatus('manual')">⚠️ Manual Review</button>
                </div>
            </div>
"""
    
    # Category sections
    for cat in sorted(by_category.keys()):
        items = by_category[cat]
        cat_correct = sum(1 for io in items if io.get('is_correct') is True)
        cat_incorrect = sum(1 for io in items if io.get('is_correct') is False)
        cat_manual = sum(1 for io in items if io.get('is_correct') is None)
        cat_total = len(items)
        
        html_content += f"""
            <div class="section category-section" data-category="{cat}">
                <div class="category-header">
                    <div class="category-title">{cat.replace("_", " ").title()}</div>
                    <div class="category-stats">
                        <span class="stat-badge correct">✅ {cat_correct} Correct</span>
                        <span class="stat-badge incorrect">❌ {cat_incorrect} Incorrect</span>
                        <span class="stat-badge manual">⚠️ {cat_manual} Manual</span>
                        <span class="stat-badge" style="background: #e0e0e0; color: #333;">📊 {cat_total} Total</span>
                    </div>
                </div>
                
                <div class="io-grid">
"""
        
        # IO cards
        for io_item in items:
            status_class = "manual"
            if io_item.get('is_correct') is True:
                status_class = "correct"
            elif io_item.get('is_correct') is False:
                status_class = "incorrect"
            
            eval_type = io_item.get('evaluation_type', 'manual_review')
            is_correct = io_item.get('is_correct')
            
            if is_correct is True:
                status_text = "✅ Correct"
            elif is_correct is False:
                status_text = "❌ Incorrect"
            else:
                status_text = "⚠️ Needs Review"
            
            html_content += f"""
                    <div class="io-card {status_class}" data-status="{status_class}" data-category="{cat}">
                        <div class="io-header">
                            <div class="io-id">{io_item.get('prompt_id', 'Unknown')}</div>
                            <div class="io-metrics">
                                <span class="metric">⏱️ {io_item.get('latency_ms', 0):.1f}ms</span>
                                <span class="metric">{eval_type.replace('_', ' ').title()}</span>
                            </div>
                        </div>
                        
                        <div class="io-content">
                            <div class="io-label">📤 Input:</div>
                            <div class="io-text">{io_item.get('input', '')}</div>
                        </div>
                        
                        <div class="io-content">
                            <div class="io-label">📤 Model Output:</div>
                            <div class="io-text output">{io_item.get('output', '')}</div>
                        </div>
                        
                        <div class="io-content">
                            <div class="io-label">✅ Expected:</div>
                            <div class="io-text expected">{io_item.get('expected', '')}</div>
                        </div>
                        
                        <div class="io-content">
                            <div class="io-label">🔍 Extracted:</div>
                            <div class="io-text extracted">{io_item.get('extracted', 'N/A')}</div>
                        </div>
                        
                        <div class="evaluation {status_class}">
                            <strong>Status:</strong> {status_text}
                        </div>
                    </div>
"""
        
        html_content += """
                </div>
            </div>
"""
    
    # Add JavaScript for filtering
    html_content += """
        </div>
    </div>
    
    <script>
        function filterCategory(category) {
            document.querySelectorAll('.category-section').forEach(el => {
                if (category === 'all' || el.dataset.category === category) {
                    el.style.display = 'block';
                } else {
                    el.style.display = 'none';
                }
            });
            
            document.querySelectorAll('.filter-btn').forEach(btn => {
                btn.classList.remove('active');
                if (btn.textContent.toLowerCase().includes(category === 'all' ? 'all' : category.replace('_', ' '))) {
                    btn.classList.add('active');
                }
            });
        }
        
        function filterStatus(status) {
            document.querySelectorAll('.io-card').forEach(el => {
                if (status === 'all' || el.dataset.status === status) {
                    el.style.display = 'block';
                } else {
                    el.style.display = 'none';
                }
            });
            
            document.querySelectorAll('.filter-btn').forEach(btn => {
                btn.classList.remove('active');
                if (btn.textContent.toLowerCase().includes(status)) {
                    btn.classList.add('active');
                }
            });
        }
    </script>
</body>
</html>
"""
    
    with open(output_file, 'w') as f:
        f.write(html_content)
    
    print(f"Reasoning benchmark report saved to: {output_file}")
    print(f"Total items: {total_items}")
    print(f"Auto-evaluated: {len(auto_evaluated)} ({auto_accuracy:.1f}% accuracy)")
    print(f"Manual review: {len(manual_review)}")


def main():
    if len(sys.argv) < 2:
        print("Usage: generate_reasoning_report.py <detailed_io.json> [model_name] [output_file]")
        print("  detailed_io.json: Path to the detailed IO JSON file")
        print("  model_name: Model being tested (optional)")
        print("  output_file: Output HTML file (optional, default: reasoning_report.html)")
        sys.exit(1)
    
    io_file = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else "Unknown Model"
    output_file = sys.argv[3] if len(sys.argv) > 3 else "reasoning_report.html"
    
    generate_reasoning_html_report(io_file, output_file, model)


if __name__ == "__main__":
    main()
