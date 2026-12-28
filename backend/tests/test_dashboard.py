import unittest
from sqlalchemy.dialects import mysql
from app.api.routes import dashboard_summary
from app.models.entities import User

class EmptyRows:
    def all(self): return []
    def mappings(self): return self

class CompileOnlyDB:
    def _check(self, statement): statement.compile(dialect=mysql.dialect())
    def scalar(self, statement): self._check(statement); return 0
    def execute(self, statement): self._check(statement); return EmptyRows()
    def scalars(self, statement): self._check(statement); return EmptyRows()

class DashboardTests(unittest.TestCase):
    def test_empty_dashboard_compiles_mysql_queries_and_returns_zero_counts(self):
        result=dashboard_summary(db=CompileOnlyDB(),user=User(id=5,role="researcher"))
        self.assertEqual(result["patients"],0)
        self.assertEqual(result["analyses"],0)
        self.assertEqual(result["waiting_for_review"],0)
        for key in ("outcomes","worklist","recent_analyses","reviews","follow_up","activity"):
            self.assertEqual(result[key],[],key)

if __name__ == "__main__": unittest.main()
