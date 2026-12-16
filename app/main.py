from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Employee Analytics API")


class Employee(BaseModel):
    name: str
    department: str
    salary: float


employees = [
    Employee(name="John", department="IT", salary=80000),
    Employee(name="Mary", department="HR", salary=60000),
    Employee(name="David", department="IT", salary=90000),
]

@app.get("/")
def home():
    return {"message": "Employee Analytics API running"}

@app.get("/employees")
def get_employees():
    return employees

@app.post("/employees")
def add_employee(employee: Employee):
    employees.append(employee)
    return employee

@app.get("/analytics/average-salary")
def average_salary():
    if not employees:
        raise HTTPException(status_code=404, detail="No employees found")

    avg = sum(e.salary for e in employees) / len(employees)

    return {"average_salary": round(avg, 2)}

@app.get("/analytics/department")
def department_salary():
    result = {}
    for employee in employees:
        result.setdefault(employee.department, []).append(employee.salary)
    return {
        department: {
            "average_salary": round(sum(salaries) / len(salaries), 2),
            "employee_count": len(salaries),
        }
        for department, salaries in result.items()
    }