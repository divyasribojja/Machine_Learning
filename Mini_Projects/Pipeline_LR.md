\# 1. preprocessing

frame = pd.get\_dummies(frame, drop\_first=True)



X = frame.drop('price', axis=1)

y = np.log1p(frame\['price'])



\# 2. split

X\_train, X\_test, y\_train, y\_test = train\_test\_split(...)



\# 3. scaling

scaler = StandardScaler()

X\_train = scaler.fit\_transform(X\_train)

X\_test = scaler.transform(X\_test)



\# 4. model

model = Ridge()

model.fit(X\_train, y\_train)



\# 5. predict

y\_pred = np.expm1(model.predict(X\_test))

