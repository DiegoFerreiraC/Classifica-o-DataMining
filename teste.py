import pandas # biblioteca para trabalhar dados em tabelas 
from sklearn.tree import DecisionTreeClassifier # arvore de decisão

#cria um dicionario
dados = {
    "horas_estudo": [2, 5, 1, 8, 7, 3, 6, 4],
    "faltas": [10, 2, 12, 1, 3, 8, 2, 6],
    "aprovado": [0, 1, 0, 1, 1, 0, 1, 0]
}
# transforma o dicionario em uma tabela, uma tabela carregada na memoria
df = pandas.DataFrame(dados)

x = df[["horas_estudo", "faltas"]] #variaveis que são usadas para prever

y = df["aprovado"] # variavel que é o quer ser previsto

modelo = DecisionTreeClassifier() # objeto para instanciar a árvore

modelo.fit(x, y)# aprende com os dados 

novo_aluno = [[2, 10]] # teste

resultado = modelo.predict(novo_aluno) # puxando o objeto para ele prever

if resultado[0] == 1: #transforma o 0 e 1 recebido de resultado
    print("O aluno será APROVADO.")
else:
    print("O aluno será REPROVADO.")