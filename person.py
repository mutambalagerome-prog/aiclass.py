class Person:
    def _init_(self,name,age):
        self.name=name # self.name store thename
        self.age=age # self.age store the age
        def greet(self):
            print(f'I am {self.name} and i am {self.age}')

# creating an object instance or of Person
individu1=Person("peace",30)
individu2=Person('Quenn',12)
individu3=Person('Exauce',10)
individu4=Person('Rose',15)

# calling the greet method on the object
individu1.greet()
individu2.greet()
individu3.greet()
individu4.greet()
