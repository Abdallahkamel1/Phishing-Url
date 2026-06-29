from datetime import date
from markupsafe import Markup
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import MySQLdb.cursors
import re
import mysql.connector
from predict import predict
from flask_table import Table, Col

app = Flask(__name__)

try:
    conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",
    database="besave"
    )
    mesage = 'Connected'
except mysql.connector.Error as e:
    mesage = 'Not Connected'

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/logout')
def logout():
    return redirect(url_for('index'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    message = ''
    if request.method == 'POST' and 'email' in request.form and 'pass' in request.form:
        email = request.form['email']
        password = request.form['pass']
        mycursor = conn.cursor()
        mycursor.execute('SELECT * FROM `users` WHERE `userEmail` = %s AND `userPass` = %s', (email, password))
        user = mycursor.fetchone()
        if user:
            fetched_role = user[3]
            if fetched_role == 'admin':
                conn.commit()  # Moved conn.commit() here
                return render_template('admin.html', mesage=message)
            else:
                conn.commit()  # Moved conn.commit() here
                return render_template('user.html', mesage=message)
        else:
            message = 'Please enter correct email and password'
            return render_template('login.html', mesage=message)
    else:
        message = ''
        return render_template('login.html', mesage=message)


@app.route('/forget', methods=['GET', 'POST'])
def forget():
    return render_template('forget.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    mesage = ''
    if request.method == 'POST' and 'email' in request.form and 'pass' in request.form:
        email = request.form['email']
        password = request.form['pass']
        mycursor = conn.cursor()
        mycursor.execute('SELECT * FROM `users` WHERE `userEmail` = %s', (email,))
        user = mycursor.fetchone()
        if user:
            conn.commit()
            message = 'Email already found'
            return render_template('signup.html', mesage=message)
        else:
            conn.commit()
            message = ''
            mycursor.execute('INSERT INTO `users` (`userEmail`, `userPass`) VALUES (%s, %s)', (email, password,))
            return render_template('login.html', mesage=message)
    else:
        return render_template('signup.html', mesage = mesage)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/admin')
def admin():
    return render_template('admin.html')

@app.route('/user')
def user():
    return render_template('user.html')

@app.route('/addSite')
def addSite():
    day = date.today()
    value = request.args.get('value')
    msg = request.args.get('msg')
    mycursor = conn.cursor()
    mycursor.execute('SELECT * FROM `requests` WHERE `siteURL` = %s', (value,))
    site = mycursor.fetchone()
    if site:
        conn.commit()
        message = 'Site already requested'
        return render_template('user.html', mesage=message)
    else:
        conn.commit()
        mycursor.execute('INSERT INTO `requests` (`siteURL`, `requestDate`, `siteLegal`) VALUES (%s, %s, %s)', (value, day, msg,))
        mesage =''
        return render_template('user.html', mesage = mesage)

class ItemTable(Table):
    site = Col('siteURL')
    req_date = Col('requestDate')
    req_legal = Col('siteLegal')
    req_id = Col('requestID')

class Item(object):
    def __init__(self, site, req_date, req_legal, req_id):
        self.site = site
        self.req_date = req_date
        self.req_legal = req_legal
        self.req_id = req_id

@app.route('/view_requests', methods=['GET', 'POST'])
def view_requests():
    state = 'wait'
    mycursor = conn.cursor()
    conn.commit()
    mycursor.execute('SELECT * FROM `requests` WHERE `requestState` = "wait"')
    data = mycursor.fetchall()
    mycursor.close()
    return render_template('view_requests.html', mesage=data) 

@app.route('/accept/<string:id_data>', methods = ['GET'])
def accept(id_data):
    mycursor = conn.cursor()
    conn.commit()
    mycursor.execute('UPDATE `requests` SET `requestState` = "Accepted" WHERE `requestID` = %s', (id_data, ))
    mycursor.close()
    return render_template('admin.html')

@app.route('/reject/<string:id_data>', methods = ['GET'])
def reject(id_data):
    mycursor = conn.cursor()
    conn.commit()
    mycursor.execute('UPDATE `requests` SET `requestState` = "Rejected" WHERE `requestID` = %s', (id_data, ))
    mycursor.close()
    return render_template('admin.html')

@app.route('/add_threat', methods=['GET', 'POST'])
def add_threat():
    mesage = ''
    if request.method == 'POST' and 'url' in request.form and 'title' in request.form and 'reason' in request.form:
        url = request.form['url']
        title = request.form['title']
        reason = request.form['reason']

        mycursor = conn.cursor()
        mycursor.execute('SELECT * FROM `threats` WHERE `threatURL` = %s', (url,))
        site = mycursor.fetchone()

        if site:
            conn.commit()
            message = 'Threat Site already found'
            return render_template('add_threat.html', mesage=message)
        else:
            conn.commit()
            message = 'New Threat Site added successfully!'
            mycursor.execute('INSERT INTO `threats` (`threatTitle`, `threatURL`, `threatReason`) VALUES (%s, %s, %s)', (title, url, reason,))
            return render_template('add_threat.html', mesage=message)
    else:
        return render_template('add_threat.html', mesage = mesage)

@app.route('/check', methods=['GET', 'POST'])
def check():
    mesage = ''
    if request.method == 'POST' and 'url' in request.form:
        url = request.form['url']
        #Check for the url in the threats table 
        mycursor = conn.cursor()
        mycursor.execute('SELECT * FROM `threats` WHERE `threatURL` = %s', (url,))
        site = mycursor.fetchone()
        if site:
            conn.commit()
            message = 'Not Legitmate Site'
            return render_template('predict.html', mesage = message, url= url)
        else:
            conn.commit()
            state = "Accepted"
            mycursor.execute('SELECT * FROM `requests` WHERE `siteURL` = %s AND `requestState` = %s' , (url, state,))
            site2 = mycursor.fetchone()
            if site2:
                conn.commit()
                message = site2[3]
                return render_template('predict.html', mesage = message, url= url)
            else:
                prediction = predict(url)
                if prediction >= 0.5:
                    prediction = "Legitmate Site"
                else:
                    prediction = "Not Legitmate Site"
                return render_template('predict.html', mesage = prediction, url= url)
    else:
        return render_template('user.html', mesage = mesage)

@app.route('/search', methods=['GET', 'POST'])
def search():
    mesage = ''
    if request.method == 'POST' and 'url' in request.form:
        url = request.form['url']
        #Check for the url in the threats table 
        mycursor = conn.cursor()
        mycursor.execute('SELECT * FROM `threats` WHERE `threatURL` = %s', (url,))
        site = mycursor.fetchone()
        if site:
            conn.commit()
            message = 'Not Legitmate Site'
            return render_template('search.html', mesage = message, url= url)
        else:
            conn.commit()
            state = "Accepted"
            mycursor.execute('SELECT * FROM `requests` WHERE `siteURL` = %s AND `requestState` = %s' , (url, state,))
            site2 = mycursor.fetchone()
            if site2:
                conn.commit()
                message = site2[3]
                return render_template('search.html', mesage = message, url= url)
            else:
                prediction = predict(url)
                if prediction >= 0.5:
                    prediction = "Legitmate Site"
                else:
                    prediction = "Not Legitmate Site"
                return render_template('search.html', mesage = prediction, url= url)
    else:
        return render_template('user.html', mesage = mesage)

if __name__ == '__main__':
    app.run(debug=True)
