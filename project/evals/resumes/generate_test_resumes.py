"""Generate 5 synthetic test resumes as PDF files using reportlab.

Resumes:
1. fresher_01 - CS fresher, single-column, clean layout
2. fresher_02 - Fresher with messy two-column-ish layout
3. junior_01  - Junior backend dev, 2 years exp
4. junior_02  - Junior fullstack, internship + 1 year
5. mid_01     - Mid-level backend, 4 years, team lead
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch, mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether,
)
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent

styles = getSampleStyleSheet()
name_style = ParagraphStyle("Name", parent=styles["Heading1"], fontSize=18, spaceAfter=4, alignment=TA_CENTER)
contact_style = ParagraphStyle("Contact", parent=styles["Normal"], fontSize=9, alignment=TA_CENTER, textColor=colors.grey)
section_style = ParagraphStyle("Section", parent=styles["Heading2"], fontSize=12, spaceAfter=4, spaceBefore=10, textColor=colors.HexColor("#2c3e50"))
body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10, spaceAfter=4, leading=13)
bullet_style = ParagraphStyle("Bullet", parent=body_style, leftIndent=18, bulletIndent=6)
small_style = ParagraphStyle("Small", parent=styles["Normal"], fontSize=9, textColor=colors.grey)


def hr():
    return HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey, spaceAfter=6)


def section(title):
    return Paragraph(title.upper(), section_style)


def build_fresher_01():
    doc = SimpleDocTemplate(str(OUTPUT_DIR / "fresher_01.pdf"), pagesize=A4,
                            topMargin=0.5*inch, bottomMargin=0.5*inch)
    story = []
    story.append(Paragraph("Rahul Sharma", name_style))
    story.append(Paragraph("rahul.sharma@email.com | +91 98765 43210 | Pune, India | github.com/rahulsharma", contact_style))
    story.append(hr())

    story.append(section("Education"))
    story.append(Paragraph("<b>B.Tech Computer Science</b> — Pune Institute of Technology (2022-2026)", body_style))
    story.append(Paragraph("CGPA: 8.2/10 | Relevant courses: Data Structures, DBMS, Operating Systems, Computer Networks", body_style))

    story.append(section("Technical Skills"))
    story.append(Paragraph("<b>Languages:</b> Python, Java, JavaScript, SQL", body_style))
    story.append(Paragraph("<b>Frameworks:</b> Django, Flask, React", body_style))
    story.append(Paragraph("<b>Databases:</b> PostgreSQL, MongoDB", body_style))
    story.append(Paragraph("<b>Tools:</b> Git, Docker, Linux, VS Code", body_style))

    story.append(section("Projects"))
    story.append(Paragraph("<b>BookSwap - Campus Book Exchange Platform</b>", body_style))
    story.append(Paragraph("Built a full-stack web app where students can list, search, and exchange textbooks. Used Django REST framework for the API and React for the frontend. PostgreSQL for storage with full-text search on book titles.", bullet_style))
    story.append(Paragraph("Tech: Python, Django, React, PostgreSQL, Docker", small_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>WeatherBot - Telegram Weather Alert Bot</b>", body_style))
    story.append(Paragraph("Python Telegram bot that sends daily weather alerts for saved cities. Uses OpenWeatherMap API, stores user preferences in MongoDB. Deployed on a free-tier VM with cron scheduling.", bullet_style))
    story.append(Paragraph("Tech: Python, MongoDB, Telegram API", small_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>SQLite Clone - Database Engine from Scratch</b>", body_style))
    story.append(Paragraph("Implemented a simplified database engine in Java supporting CREATE TABLE, INSERT, SELECT with WHERE clauses, and B-tree indexing. Wrote unit tests covering 40+ query patterns.", bullet_style))
    story.append(Paragraph("Tech: Java, B-tree, file I/O", small_style))

    story.append(section("Certifications"))
    story.append(Paragraph("AWS Cloud Practitioner (2025) | HackerRank Python Gold Badge", body_style))

    doc.build(story)
    print("Created fresher_01.pdf")


def build_fresher_02():
    """Messier layout with tables to simulate two-column sections."""
    doc = SimpleDocTemplate(str(OUTPUT_DIR / "fresher_02.pdf"), pagesize=A4,
                            topMargin=0.5*inch, bottomMargin=0.5*inch)
    story = []
    story.append(Paragraph("Priya Nair", name_style))
    story.append(Paragraph("priya.nair@gmail.com | Mumbai | linkedin.com/in/priyanair", contact_style))
    story.append(hr())

    # Two-column skills section using a table
    story.append(section("Skills & Tools"))
    skills_data = [
        [Paragraph("<b>Backend:</b> Python, Node.js, Express", body_style),
         Paragraph("<b>Frontend:</b> HTML, CSS, Bootstrap", body_style)],
        [Paragraph("<b>Database:</b> MySQL, Redis", body_style),
         Paragraph("<b>DevOps:</b> Git, AWS EC2, Nginx", body_style)],
        [Paragraph("<b>Languages:</b> C++, Python, JavaScript", body_style),
         Paragraph("<b>Other:</b> REST APIs, Agile, Jira", body_style)],
    ]
    t = Table(skills_data, colWidths=[250, 250])
    t.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 2),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ]))
    story.append(t)

    story.append(section("Education"))
    story.append(Paragraph("<b>B.E. Information Technology</b> — Mumbai University (2023-2027)", body_style))
    story.append(Paragraph("GPA: 7.8/10", body_style))

    story.append(section("Internship"))
    story.append(Paragraph("<b>Backend Intern</b> — TechStartup Pvt Ltd (May-Jul 2025)", body_style))
    story.append(Paragraph("Worked on REST API development using Node.js and Express. Wrote database migrations for MySQL. Set up basic CI/CD with GitHub Actions.", bullet_style))

    story.append(section("Projects"))
    story.append(Paragraph("<b>ExpenseTracker Pro</b>", body_style))
    story.append(Paragraph("Personal finance tracker with budget categories, recurring expenses, and monthly reports. Node.js backend with MySQL, deployed on AWS EC2 behind Nginx reverse proxy.", bullet_style))
    story.append(Paragraph("Tech stack: Node.js, Express, MySQL, AWS EC2, Nginx", small_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>ChatRoom - Real-time Messaging App</b>", body_style))
    story.append(Paragraph("WebSocket-based chat application supporting multiple rooms, typing indicators, and message history. Used Redis for pub/sub between server instances.", bullet_style))
    story.append(Paragraph("Tech stack: Node.js, Socket.IO, Redis, Bootstrap", small_style))

    doc.build(story)
    print("Created fresher_02.pdf")


def build_junior_01():
    doc = SimpleDocTemplate(str(OUTPUT_DIR / "junior_01.pdf"), pagesize=A4,
                            topMargin=0.5*inch, bottomMargin=0.5*inch)
    story = []
    story.append(Paragraph("Aditya Kulkarni", name_style))
    story.append(Paragraph("aditya.k@email.com | +91 99887 76655 | Bangalore | github.com/adityak", contact_style))
    story.append(hr())

    story.append(section("Summary"))
    story.append(Paragraph("Backend developer with 2 years of experience building Python microservices at scale. Comfortable with distributed systems, message queues, and observability tooling.", body_style))

    story.append(section("Experience"))
    story.append(Paragraph("<b>Software Engineer</b> — Flipkart (Jul 2024 - Present)", body_style))
    story.append(Paragraph("Developed and maintained 3 Python microservices handling 50K RPM for the catalog ingestion pipeline. Integrated Kafka consumers for real-time product updates. Reduced p99 latency by 40% by switching from synchronous DB calls to async with SQLAlchemy + asyncio.", bullet_style))

    story.append(Spacer(1, 4))
    story.append(Paragraph("<b>Junior Developer</b> — Infosys (Aug 2022 - Jun 2024)", body_style))
    story.append(Paragraph("Built internal tooling in Python/Flask for the QA team. Wrote SQL migration scripts for Oracle to PostgreSQL migration. Automated deployment scripts with Ansible.", bullet_style))

    story.append(section("Education"))
    story.append(Paragraph("<b>B.Tech Computer Science</b> — RVCE Bangalore (2018-2022)", body_style))

    story.append(section("Technical Skills"))
    story.append(Paragraph("<b>Languages:</b> Python, Go, SQL, Bash", body_style))
    story.append(Paragraph("<b>Frameworks:</b> FastAPI, Flask, SQLAlchemy, Celery", body_style))
    story.append(Paragraph("<b>Infrastructure:</b> Kafka, Redis, PostgreSQL, Docker, Kubernetes, Prometheus, Grafana", body_style))
    story.append(Paragraph("<b>Cloud:</b> AWS (EC2, S3, SQS, Lambda)", body_style))

    story.append(section("Projects"))
    story.append(Paragraph("<b>URL Shortener Service</b>", body_style))
    story.append(Paragraph("High-throughput URL shortener built with FastAPI and Redis for caching, PostgreSQL for persistence. Handles 10K req/s on a single instance. Includes analytics dashboard with click tracking.", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>Log Aggregator</b>", body_style))
    story.append(Paragraph("Custom log aggregation pipeline: Fluentd collectors -> Kafka -> Python consumer -> Elasticsearch. Built to replace a costly Datadog integration for non-production environments.", bullet_style))

    doc.build(story)
    print("Created junior_01.pdf")


def build_junior_02():
    doc = SimpleDocTemplate(str(OUTPUT_DIR / "junior_02.pdf"), pagesize=A4,
                            topMargin=0.5*inch, bottomMargin=0.5*inch)
    story = []
    story.append(Paragraph("Sneha Reddy", name_style))
    story.append(Paragraph("sneha.reddy@outlook.com | Hyderabad | linkedin.com/in/snehareddy", contact_style))
    story.append(hr())

    story.append(section("About Me"))
    story.append(Paragraph("Fullstack developer (1 year) with a bias toward backend. Built production systems with Django and deployed to AWS. Previously interned at two startups.", body_style))

    story.append(section("Work Experience"))
    story.append(Paragraph("<b>Software Developer</b> — Zoho Corp (Jan 2025 - Present)", body_style))
    story.append(Paragraph("Working on the Zoho CRM backend: Django-based REST APIs serving 200K+ daily active users. Optimised N+1 query patterns, cutting average response time from 320ms to 85ms. Wrote integration tests covering 90% of the billing module.", bullet_style))

    story.append(Spacer(1, 4))
    story.append(Paragraph("<b>Backend Intern</b> — HealthTech Startup (Jun-Dec 2024)", body_style))
    story.append(Paragraph("Built appointment scheduling API with Django REST Framework. Integrated Razorpay payment gateway for teleconsultation payments.", bullet_style))

    story.append(Spacer(1, 4))
    story.append(Paragraph("<b>Frontend Intern</b> — EdTech Startup (Jan-May 2024)", body_style))
    story.append(Paragraph("Built React components for the student dashboard. Worked with Redux for state management and Chart.js for grade visualisation.", bullet_style))

    story.append(section("Education"))
    story.append(Paragraph("<b>B.Tech CSE</b> — JNTU Hyderabad (2020-2024) | CGPA: 8.5", body_style))

    story.append(section("Skills"))
    story.append(Paragraph("Python, Django, Django REST Framework, React, Redux, PostgreSQL, Redis, Celery, AWS (EC2, RDS, S3), Docker, Git, Razorpay API, Chart.js", body_style))

    story.append(section("Projects"))
    story.append(Paragraph("<b>MediConnect - Telemedicine Platform</b>", body_style))
    story.append(Paragraph("End-to-end telemedicine platform: patient registration, doctor matching, video call scheduling, and prescription management. Django backend with Celery for async tasks (email reminders, PDF report generation). Deployed on AWS with RDS and S3.", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>GradeViz - Student Performance Dashboard</b>", body_style))
    story.append(Paragraph("React SPA visualising student grades across semesters with interactive charts. Fetches data from a Django API. Used Chart.js for bar/line/radar charts and exported reports to PDF.", bullet_style))

    doc.build(story)
    print("Created junior_02.pdf")


def build_mid_01():
    doc = SimpleDocTemplate(str(OUTPUT_DIR / "mid_01.pdf"), pagesize=A4,
                            topMargin=0.5*inch, bottomMargin=0.5*inch)
    story = []
    story.append(Paragraph("Vikram Patel", name_style))
    story.append(Paragraph("vikram.patel@protonmail.com | +91 88776 55443 | Bangalore | github.com/vikrampatel", contact_style))
    story.append(hr())

    story.append(section("Summary"))
    story.append(Paragraph("Backend engineer with 4+ years building distributed systems in Python and Go. Led a 4-person team shipping Flipkart's real-time pricing engine. Strong in system design, database internals, and performance engineering.", body_style))

    story.append(section("Experience"))
    story.append(Paragraph("<b>Senior Software Engineer</b> — Flipkart (Mar 2024 - Present)", body_style))
    story.append(Paragraph("Leading the real-time pricing engine team (4 engineers). Designed an event-driven architecture with Kafka Streams that processes 2M price updates/hour with sub-second propagation to the product page. Migrated pricing rules from a monolithic Postgres query to a Redis-backed evaluation engine, cutting p99 from 450ms to 12ms.", bullet_style))

    story.append(Spacer(1, 4))
    story.append(Paragraph("<b>Software Engineer II</b> — Flipkart (Jul 2022 - Feb 2024)", body_style))
    story.append(Paragraph("Built the seller onboarding service in Go: form validation, document verification workflow (async via SQS), and integration with the KYC provider. Handled 15K new seller registrations/month. Set up Prometheus + Grafana dashboards; on-call rotation with PagerDuty.", bullet_style))

    story.append(Spacer(1, 4))
    story.append(Paragraph("<b>Software Engineer</b> — TCS Digital (Aug 2020 - Jun 2022)", body_style))
    story.append(Paragraph("Developed Python ETL pipelines for a banking client. Migrated batch jobs from cron + shell scripts to Apache Airflow DAGs. Reduced data freshness lag from 6 hours to 45 minutes.", bullet_style))

    story.append(section("Education"))
    story.append(Paragraph("<b>B.Tech Computer Science</b> — NIT Surathkal (2016-2020) | CGPA: 8.9", body_style))

    story.append(section("Technical Skills"))
    story.append(Paragraph("<b>Languages:</b> Python, Go, SQL, Bash, Java", body_style))
    story.append(Paragraph("<b>Frameworks:</b> FastAPI, Flask, Gin, SQLAlchemy, Celery, Airflow", body_style))
    story.append(Paragraph("<b>Data:</b> PostgreSQL, Redis, Kafka, Elasticsearch, DynamoDB", body_style))
    story.append(Paragraph("<b>Infrastructure:</b> AWS (EC2, ECS, SQS, S3, Lambda, RDS), Docker, Kubernetes, Terraform, Prometheus, Grafana, PagerDuty", body_style))
    story.append(Paragraph("<b>Practices:</b> System design, event-driven architecture, CI/CD, TDD, code review", body_style))

    story.append(section("Key Projects"))
    story.append(Paragraph("<b>Real-Time Pricing Engine</b>", body_style))
    story.append(Paragraph("Event-driven pricing system processing 2M updates/hour. Kafka Streams for rule evaluation, Redis for hot path caching, PostgreSQL for audit trail. Replaced a monolithic pricing query with a streaming architecture.", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>Seller Onboarding Platform</b>", body_style))
    story.append(Paragraph("Go microservice for end-to-end seller registration: form intake, async document verification via SQS workers, KYC integration. Processes 15K registrations/month with 99.9% uptime.", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>Airflow Migration</b>", body_style))
    story.append(Paragraph("Migrated 40+ cron-based ETL jobs to Apache Airflow. Built custom operators for the client's Oracle and S3 data sources. Added SLA monitoring and Slack alerts for pipeline failures.", bullet_style))

    doc.build(story)
    print("Created mid_01.pdf")


if __name__ == "__main__":
    build_fresher_01()
    build_fresher_02()
    build_junior_01()
    build_junior_02()
    build_mid_01()
    print("\nAll 5 test resumes generated!")
