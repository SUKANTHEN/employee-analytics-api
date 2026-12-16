
import pytest
from fastapi.testclient import TestClient

from app.main import app, employees

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_employees():
    original = employees.copy()
    yield
    employees[:] = original


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "Employee Analytics API running"


def test_get_employees():
    response = client.get("/employees")

    assert response.status_code == 200
    assert len(response.json()) >= 1


def test_add_employee():
    response = client.post(
        "/employees",
        json={
            "name": "Alex",
            "department": "Finance",
            "salary": 75000
        }
    )

    assert response.status_code == 200
    assert response.json()["name"] == "Alex"


def test_average_salary():
    response = client.get("/analytics/average-salary")

    assert response.status_code == 200
    assert response.json()["average_salary"] == 76666.67


def test_department_analytics():
    response = client.get("/analytics/department")

    assert response.status_code == 200

    data = response.json()

    assert "IT" in data
    assert "HR" in data
    assert data["IT"]["employee_count"] == 2


def test_invalid_employee():
    response = client.post(
        "/employees",
        json={
            "name": "Alex",
            "department": "Finance"
        }
    )

    assert response.status_code == 422


def test_average_salary_empty_employees():
    employees.clear()

    response = client.get("/analytics/average-salary")

    assert response.status_code == 404
    assert response.json()["detail"] == "No employees found"
