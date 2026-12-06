import asyncio

from sqlalchemy import text

from src.core.database import get_engine
from src.systems.repository import create_system
from src.systems.schemas import SystemRequest

SYSTEMS = [
    {
        "name": "CRM",
        "description": "Manage customers, contacts, leads, and sales opportunities.",
    },
    {
        "name": "Inventory",
        "description": "Track products, stock levels, warehouses, and stock movements.",
    },
    {
        "name": "Sales",
        "description": "Manage quotations, sales orders, pricing, and discounts.",
    },
    {
        "name": "Purchasing",
        "description": "Manage suppliers, purchase orders, and goods received.",
    },
    {
        "name": "Accounting",
        "description": "Manage invoices, payments, expenses, and financial reports.",
    },
    {
        "name": "Human Resources",
        "description": "Manage employee records, attendance, leave, and recruitment.",
    },
    {
        "name": "Payroll",
        "description": "Calculate salaries, bonuses, deductions, and payslips.",
    },
    {
        "name": "Project Management",
        "description": "Plan projects, assign tasks, and track milestones and budgets.",
    },
    {
        "name": "Customer Support",
        "description": "Handle support tickets, customer inquiries, and service requests.",
    },
    {
        "name": "Marketing",
        "description": "Manage campaigns, audience segments, and marketing performance.",
    },
    {
        "name": "Content Management",
        "description": "Create, organize, review, and publish digital content.",
    },
    {
        "name": "Document Management",
        "description": "Store, organize, version, and share business documents.",
    },
    {
        "name": "Asset Management",
        "description": "Track equipment, asset assignments, maintenance, and depreciation.",
    },
    {
        "name": "Logistics",
        "description": "Manage shipments, delivery routes, carriers, and order tracking.",
    },
    {
        "name": "Analytics",
        "description": "Monitor business metrics through dashboards and reports.",
    },
    {
        "name": "Identity and Access",
        "description": "Manage user accounts, roles, permissions, and access policies.",
    },
    {
        "name": "Notifications",
        "description": "Manage email, SMS, and in-app notifications.",
    },
    {
        "name": "Workflow Automation",
        "description": "Automate recurring tasks, approval processes, and business rules.",
    },
    {
        "name": "Integrations",
        "description": "Connect external services and synchronize data between systems.",
    },
    {
        "name": "Audit",
        "description": "Record user actions and system changes for traceability.",
    },
    {
        "name": "Billing",
        "description": "Manage billing cycles, customer charges, and billing statements.",
    },
    {
        "name": "Subscriptions",
        "description": "Manage recurring plans, renewals, upgrades, and cancellations.",
    },
    {
        "name": "Expense Management",
        "description": "Submit, review, approve, and reimburse employee expenses.",
    },
    {
        "name": "Budgeting",
        "description": "Plan departmental budgets and compare spending against allocations.",
    },
    {
        "name": "Treasury",
        "description": "Monitor cash balances, bank accounts, and liquidity forecasts.",
    },
    {
        "name": "Tax Management",
        "description": "Track tax rates, calculate liabilities, and prepare tax reports.",
    },
    {
        "name": "Financial Planning",
        "description": "Build financial forecasts, scenarios, and long-term plans.",
    },
    {
        "name": "Credit Management",
        "description": "Assess credit limits, customer balances, and payment risk.",
    },
    {
        "name": "Collections",
        "description": "Track overdue invoices, payment reminders, and recovery actions.",
    },
    {
        "name": "Procurement",
        "description": "Manage sourcing requests, supplier bids, and purchase approvals.",
    },
    {
        "name": "Supplier Management",
        "description": "Maintain supplier profiles, qualifications, and performance reviews.",
    },
    {
        "name": "Contract Management",
        "description": "Track contract terms, approvals, renewals, and obligations.",
    },
    {
        "name": "Vendor Portal",
        "description": "Let vendors update profiles, submit invoices, and track payments.",
    },
    {
        "name": "Order Management",
        "description": "Coordinate customer orders from placement through fulfillment.",
    },
    {
        "name": "Returns Management",
        "description": "Process product returns, exchanges, and refund requests.",
    },
    {
        "name": "Point of Sale",
        "description": "Record retail transactions, discounts, and register activity.",
    },
    {
        "name": "E-commerce",
        "description": "Manage online storefronts, product listings, and checkout settings.",
    },
    {
        "name": "Product Catalog",
        "description": "Organize product details, categories, variants, and attributes.",
    },
    {
        "name": "Pricing Management",
        "description": "Maintain price lists, pricing rules, and promotional rates.",
    },
    {
        "name": "Loyalty Programs",
        "description": "Manage customer rewards, points, tiers, and redemptions.",
    },
    {
        "name": "Gift Cards",
        "description": "Issue gift cards and track balances, usage, and expiration.",
    },
    {
        "name": "Warranty Management",
        "description": "Track warranty coverage, claims, repairs, and replacements.",
    },
    {
        "name": "Field Service",
        "description": "Schedule service visits, assign technicians, and record work.",
    },
    {
        "name": "Service Level Management",
        "description": "Define service targets and monitor response and resolution times.",
    },
    {
        "name": "Knowledge Base",
        "description": "Publish searchable articles, guides, and troubleshooting resources.",
    },
    {
        "name": "Live Chat",
        "description": "Manage real-time customer conversations and chat assignments.",
    },
    {
        "name": "Call Center",
        "description": "Route calls, manage agent queues, and track call outcomes.",
    },
    {
        "name": "Customer Feedback",
        "description": "Collect customer feedback and track follow-up actions.",
    },
    {
        "name": "Survey Management",
        "description": "Design surveys, collect responses, and summarize results.",
    },
    {
        "name": "Community Management",
        "description": "Moderate forums, manage members, and track community activity.",
    },
    {
        "name": "Event Management",
        "description": "Plan events, manage registrations, and coordinate attendees.",
    },
    {
        "name": "Webinar Management",
        "description": "Schedule webinars, register participants, and track attendance.",
    },
    {
        "name": "Appointment Scheduling",
        "description": "Manage booking availability, appointments, and reminders.",
    },
    {
        "name": "Resource Scheduling",
        "description": "Allocate shared resources and resolve scheduling conflicts.",
    },
    {
        "name": "Meeting Management",
        "description": "Organize meeting agendas, minutes, decisions, and action items.",
    },
    {
        "name": "Task Management",
        "description": "Assign tasks, set deadlines, and monitor completion.",
    },
    {
        "name": "Time Tracking",
        "description": "Record work hours and allocate time to projects and clients.",
    },
    {
        "name": "Timesheet Management",
        "description": "Collect, review, and approve employee timesheets.",
    },
    {
        "name": "Workforce Planning",
        "description": "Forecast staffing needs and plan workforce allocations.",
    },
    {
        "name": "Shift Scheduling",
        "description": "Create staff rosters and manage shift swaps and coverage.",
    },
    {
        "name": "Employee Onboarding",
        "description": "Coordinate new hire paperwork, equipment, and orientation tasks.",
    },
    {
        "name": "Employee Offboarding",
        "description": "Track exit tasks, access removal, and equipment returns.",
    },
    {
        "name": "Performance Management",
        "description": "Set employee goals and manage performance review cycles.",
    },
    {
        "name": "Learning Management",
        "description": "Deliver courses, assign training, and track learner progress.",
    },
    {
        "name": "Certification Management",
        "description": "Track professional credentials, renewals, and expiration dates.",
    },
    {
        "name": "Benefits Administration",
        "description": "Manage employee benefit plans, enrollments, and eligibility.",
    },
    {
        "name": "Employee Engagement",
        "description": "Run engagement programs and monitor employee participation.",
    },
    {
        "name": "Travel Management",
        "description": "Coordinate business travel requests, bookings, and itineraries.",
    },
    {
        "name": "Visitor Management",
        "description": "Register visitors, issue passes, and track check-ins.",
    },
    {
        "name": "Facilities Management",
        "description": "Manage building services, facility requests, and space usage.",
    },
    {
        "name": "Space Planning",
        "description": "Plan office layouts, seating assignments, and occupancy.",
    },
    {
        "name": "Maintenance Management",
        "description": "Schedule preventive maintenance and track repair work orders.",
    },
    {
        "name": "Fleet Management",
        "description": "Track vehicles, drivers, service schedules, and fuel usage.",
    },
    {
        "name": "Transportation Planning",
        "description": "Plan transport capacity, shipping schedules, and load assignments.",
    },
    {
        "name": "Warehouse Management",
        "description": "Manage storage locations, picking, packing, and warehouse tasks.",
    },
    {
        "name": "Demand Planning",
        "description": "Forecast product demand and plan replenishment requirements.",
    },
    {
        "name": "Supply Chain Planning",
        "description": "Coordinate supply availability, production needs, and delivery plans.",
    },
    {
        "name": "Manufacturing",
        "description": "Manage production orders, shop floor activity, and output.",
    },
    {
        "name": "Production Scheduling",
        "description": "Schedule production runs and allocate machines and labor.",
    },
    {
        "name": "Bill of Materials",
        "description": "Maintain product component lists, quantities, and revisions.",
    },
    {
        "name": "Quality Management",
        "description": "Record inspections, quality checks, and corrective actions.",
    },
    {
        "name": "Product Lifecycle",
        "description": "Track product development stages, releases, and retirement.",
    },
    {
        "name": "Engineering Changes",
        "description": "Review and approve changes to product designs and specifications.",
    },
    {
        "name": "Research and Development",
        "description": "Track research initiatives, experiments, and development milestones.",
    },
    {
        "name": "Laboratory Management",
        "description": "Manage laboratory samples, test requests, and results.",
    },
    {
        "name": "Equipment Calibration",
        "description": "Schedule calibrations and record equipment accuracy checks.",
    },
    {
        "name": "Health and Safety",
        "description": "Track workplace hazards, safety inspections, and incidents.",
    },
    {
        "name": "Environmental Management",
        "description": "Monitor environmental metrics, permits, and improvement actions.",
    },
    {
        "name": "Sustainability Reporting",
        "description": "Collect sustainability data and report progress against targets.",
    },
    {
        "name": "Energy Management",
        "description": "Track energy consumption, utility costs, and efficiency projects.",
    },
    {
        "name": "Waste Management",
        "description": "Track waste streams, disposal records, and recycling activity.",
    },
    {
        "name": "Compliance Management",
        "description": "Track regulatory requirements, controls, and compliance reviews.",
    },
    {
        "name": "Risk Management",
        "description": "Assess business risks and track mitigation plans and owners.",
    },
    {
        "name": "Policy Management",
        "description": "Publish policies and track reviews and employee acknowledgments.",
    },
    {
        "name": "Incident Management",
        "description": "Record incidents, coordinate responses, and track resolutions.",
    },
    {
        "name": "Business Continuity",
        "description": "Maintain continuity plans, recovery procedures, and exercise results.",
    },
    {
        "name": "Disaster Recovery",
        "description": "Manage recovery plans, backup verification, and recovery exercises.",
    },
    {
        "name": "Security Operations",
        "description": "Monitor security alerts and coordinate investigation workflows.",
    },
    {
        "name": "Vulnerability Management",
        "description": "Track security findings, remediation owners, and resolution status.",
    },
    {
        "name": "Data Privacy",
        "description": "Manage consent records, privacy requests, and data retention rules.",
    },
    {
        "name": "Data Governance",
        "description": "Define data ownership, quality rules, and governance policies.",
    },
    {
        "name": "Data Catalog",
        "description": "Document datasets, data definitions, and source ownership.",
    },
    {
        "name": "Data Quality",
        "description": "Monitor data validation results and track quality issues.",
    },
    {
        "name": "Master Data Management",
        "description": "Maintain consistent reference records across business systems.",
    },
    {
        "name": "Backup Management",
        "description": "Schedule backups and track retention and restore operations.",
    },
    {
        "name": "API Management",
        "description": "Maintain API definitions, access credentials, and usage metrics.",
    },
    {
        "name": "Release Management",
        "description": "Plan software releases, approvals, and deployment schedules.",
    },
    {
        "name": "Change Management",
        "description": "Review operational changes and coordinate implementation approvals.",
    },
    {
        "name": "Configuration Management",
        "description": "Track configuration items, dependencies, and change history.",
    },
    {
        "name": "IT Service Desk",
        "description": "Manage internal IT requests, incidents, and support assignments.",
    },
    {
        "name": "Software Licensing",
        "description": "Track software licenses, assignments, renewals, and usage.",
    },
    {
        "name": "Infrastructure Monitoring",
        "description": "Monitor server health, service availability, and system alerts.",
    },
    {
        "name": "Capacity Planning",
        "description": "Forecast infrastructure needs and track resource utilization.",
    },
    {
        "name": "Digital Asset Management",
        "description": "Organize images, videos, and other reusable media assets.",
    },
    {
        "name": "Brand Management",
        "description": "Maintain brand guidelines, approved assets, and review workflows.",
    },
    {
        "name": "Social Media Management",
        "description": "Schedule social posts and track account engagement.",
    },
    {
        "name": "Search Optimization",
        "description": "Track search keywords, page improvements, and visibility metrics.",
    },
    {
        "name": "Affiliate Management",
        "description": "Manage affiliate partners, referral activity, and commissions.",
    },
    {
        "name": "Partner Management",
        "description": "Track partner relationships, agreements, and joint initiatives.",
    },
    {
        "name": "Grant Management",
        "description": "Manage grant applications, awards, budgets, and reporting deadlines.",
    },
]


async def seed_db():
    engine = get_engine()
    try:
        async with engine.begin() as db:
            for item in SYSTEMS:
                existing = await db.scalar(
                    text("SELECT id FROM systems WHERE name = :name"),
                    {"name": item["name"]},
                )
                if existing is None:
                    await create_system(db, SystemRequest(**item))
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(seed_db())
